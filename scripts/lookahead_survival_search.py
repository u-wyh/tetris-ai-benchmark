"""Compare legal recovery plans using only the public board and Next3."""

from copy import copy
from dataclasses import dataclass
from functools import reduce
from operator import and_


@dataclass(frozen=True)
class SearchConfig:
    trigger_height: int = 8
    root_candidates: int = 5
    branch_candidates: int = 4
    beam_width: int = 2
    depth: int = 4
    improvement_margin: float = 8.0


class BoardOccupancy:
    """Precompute visible occupancy shared by all placements on one board."""

    def __init__(self, board):
        self.rows = [0] * 20
        self.columns = [0] * 10
        for y, row in enumerate(board):
            for x, cell in enumerate(row):
                if cell is not None:
                    self.rows[y] |= 1 << x
                    self.columns[x] |= 1 << (19 - y)

    def placed_columns(self, cells):
        columns = self.columns.copy()
        visible = False
        for cell in cells:
            x, y = cell["x"], cell["y"]
            if y >= 0:
                columns[x] |= 1 << (19 - y)
                visible = True
        # A bit set in every column marks a complete row.
        return columns, visible and bool(reduce(and_, columns)), not visible


class SurvivalSearch:
    def __init__(self, study, config=SearchConfig()):
        from training.candidate_features import board_features, candidate_board
        from training.evaluation.fast_legal import _branch
        from training.public_lookahead import PublicSimulator
        from training.tetris_core.pieces import TYPES, collides, make_piece

        self.config = config
        self.original = study.AblationController(study.MODELS["A"], study.MODELS["BC"], "E")
        self.board_features = board_features
        self.candidate_board = candidate_board
        self.placement_branch = _branch
        self.simulator = PublicSimulator
        self.collides = collides
        self.spawns = [(kind, make_piece(kind)) for kind in TYPES]
        self.search_count = 0
        self.changes = 0

    def board_cost(self, board):
        holes, aggregate, height, bump, wells = self.board_features(board)
        center = next((len(board) - index for index, row in enumerate(board)
                       if any(cell is not None for cell in row[3:7])), 0)
        blocked = 0
        if height >= 17:
            blocked = sum(self.collides(board, kind, 0, piece["x"], piece["y"])
                          for kind, piece in self.spawns)
        return self.cost(holes, aggregate, height, bump, wells, center, blocked), blocked

    @staticmethod
    def cost(holes, aggregate, height, bump, wells, center, blocked):
        return (12 * holes + 0.18 * aggregate + 0.2 * bump + max(0, wells - 12)
                + 3 * max(0, height - 7)**2 + 5 * max(0, center - 7)**2 + 500 * blocked)

    def placement_cost(self, board, occupancy, cells):
        columns, clears_rows, lock_out = occupancy.placed_columns(cells)
        if not clears_rows:
            heights = [column.bit_length() for column in columns]
            height = max(heights)
            if height < 17:
                aggregate = sum(heights)
                holes = aggregate - sum(column.bit_count() for column in columns)
                bump = sum(abs(a - b) for a, b in zip(heights, heights[1:]))
                wells = max(0, heights[1] - heights[0]) + max(0, heights[8] - heights[9])
                wells += sum(max(0, min(heights[x - 1], heights[x + 1]) - heights[x])
                             for x in range(1, 9))
                return self.cost(holes, aggregate, height, bump, wells, max(heights[3:7]), 0), 0, 0, lock_out
        # Use the existing rules for row compaction and spawn collision.
        after, cleared, lock_out = self.candidate_board(board, cells)
        cost, blocked = self.board_cost(after)
        return cost, blocked, cleared, lock_out

    def placements(self, node, occupancy, cache):
        rows = tuple(occupancy.rows)
        public = node.get_public_observation()
        current = node.current
        # A branch depends on occupancy and its starting pose. Cache current
        # and held pieces separately so paths can be reused across roots.
        current_key = (rows, current["type"], current["rotation"], current["x"], current["y"])
        if current_key not in cache:
            cache[current_key] = self.placement_branch(public, 0, rows)
        placements = cache[current_key]
        held = node.hold or (node.queue[0] if node.queue else None)
        if node.hold_used or held is None:
            return placements
        held_key = (rows, held)
        if held_key not in cache:
            cache[held_key] = self.placement_branch(public, 1, rows)
        # Both branches are sorted, with all hold IDs after current-piece IDs.
        return placements + cache[held_key]

    def ranked_placements(self, node, placements, limit, occupancy):
        ranked = []
        costs = {}
        for placement in placements:
            action = placement["actionId"]
            cost, blocked, cleared, lock_out = self.placement_cost(node.board, occupancy, placement["occupiedCells"])
            costs[action] = cost, blocked
            ranked.append((lock_out, blocked, cost - 2 * cleared, action))
        return [row[-1] for row in sorted(ranked)[:limit]], costs

    def move(self, node, placements, action, peak, scale, start_score, costs):
        # The official transition mutates these three containers. Copy them
        # directly instead of copying a full public observation twice.
        child = copy(node)
        child.board = [row[:] for row in node.board]
        child.current = dict(node.current, matrix=[row[:] for row in node.current["matrix"]])
        child.queue = node.queue.copy()
        child._placements = placements
        child.step(action)
        cost, blocked = costs[action]
        peak = max(cost, peak)
        value = cost + 0.30 * peak - 2 * (child.score - start_score) / scale
        return child, peak, (child.phase == "over", blocked, value)

    def evaluate_root(self, initial, placements, action, costs, cache):
        scale = max(100, initial.level * 100)
        beam = [self.move(initial, placements, action, 0, scale, initial.score, costs)]
        for _ in range(1, self.config.depth):
            children = []
            for node, peak, rank in beam:
                if node.phase != "playing":
                    children.append((node, peak, rank))
                    continue
                occupancy = BoardOccupancy(node.board)
                legal = self.placements(node, occupancy, cache)
                if not legal:
                    children.append((node, peak, (True, *rank[1:])))
                    continue
                actions, costs = self.ranked_placements(node, legal, self.config.branch_candidates, occupancy)
                for option in actions:
                    children.append(self.move(node, legal, option, peak, scale, initial.score, costs))
            beam = sorted(children, key=lambda item: item[2])[:self.config.beam_width]
        return beam[0][2]

    def decide(self, observation, mask, public):
        original, trace = self.original.decide(observation, mask, public)
        height = next((len(public["board"]) - index for index, row in enumerate(public["board"])
                       if any(cell is not None for cell in row)), 0)
        selected_height = int(observation["candidate"][original, 8])
        if max(height, selected_height) < self.config.trigger_height:
            return original, False
        self.search_count += 1
        initial = self.simulator(public)
        occupancy = BoardOccupancy(initial.board)
        cache = {}
        legal = self.placements(initial, occupancy, cache)
        actions, costs = self.ranked_placements(initial, legal, self.config.root_candidates, occupancy)
        candidates = dict.fromkeys([original, trace["bc_action"], *actions])
        ranks = {action: self.evaluate_root(initial, legal, action, costs, cache)
                 for action in candidates if mask[action]}
        best = min(ranks, key=ranks.get)
        baseline = ranks[original]
        alternative = ranks[best]
        if alternative[:2] < baseline[:2] or (alternative[:2] == baseline[:2]
                                               and alternative[2] + self.config.improvement_margin < baseline[2]):
            self.changes += 1
            return best, best != original
        return original, False
