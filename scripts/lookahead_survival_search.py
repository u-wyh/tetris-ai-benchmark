"""Compare legal recovery plans using only the public board and Next3."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SearchConfig:
    trigger_height: int = 8
    root_candidates: int = 5
    branch_candidates: int = 4
    beam_width: int = 2
    depth: int = 4
    improvement_margin: float = 8.0


class SurvivalSearch:
    def __init__(self, study, config=SearchConfig()):
        from training.candidate_features import board_features, candidate_board
        from training.public_lookahead import PublicSimulator
        from training.tetris_core.pieces import TYPES, collides, make_piece

        self.config = config
        self.original = study.AblationController(study.MODELS["A"], study.MODELS["BC"], "E")
        self.board_features = board_features
        self.candidate_board = candidate_board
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
        cost = (12 * holes + 0.18 * aggregate + 0.2 * bump + max(0, wells - 12)
                + 3 * max(0, height - 7)**2 + 5 * max(0, center - 7)**2 + 500 * blocked)
        return cost, blocked

    def ranked_placements(self, node, placements, limit):
        ranked = []
        for placement in placements:
            board, cleared, lock_out = self.candidate_board(node.board, placement["occupiedCells"])
            cost, blocked = self.board_cost(board)
            ranked.append((bool(lock_out), blocked, cost - 2 * cleared, placement["actionId"]))
        return [row[-1] for row in sorted(ranked)[:limit]]

    def move(self, node, placements, action, peak, scale, start_score):
        child = node.clone()
        child._placements = placements
        child.step(action)
        cost, blocked = self.board_cost(child.board)
        peak = max(cost, peak)
        value = cost + 0.30 * peak - 2 * (child.score - start_score) / scale
        return child, peak, (child.phase == "over", blocked, value)

    def evaluate_root(self, initial, placements, action):
        scale = max(100, initial.level * 100)
        beam = [self.move(initial, placements, action, 0, scale, initial.score)]
        for _ in range(1, self.config.depth):
            children = []
            for node, peak, rank in beam:
                if node.phase != "playing":
                    children.append((node, peak, rank))
                    continue
                legal = node.get_legal_placements()
                if not legal:
                    children.append((node, peak, (True, *rank[1:])))
                    continue
                for option in self.ranked_placements(node, legal, self.config.branch_candidates):
                    children.append(self.move(node, legal, option, peak, scale, initial.score))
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
        legal = initial.get_legal_placements()
        candidates = dict.fromkeys([original, trace["bc_action"],
                                    *self.ranked_placements(initial, legal, self.config.root_candidates)])
        ranks = {action: self.evaluate_root(initial, legal, action) for action in candidates if mask[action]}
        best = min(ranks, key=ranks.get)
        baseline = ranks[original]
        alternative = ranks[best]
        if alternative[:2] < baseline[:2] or (alternative[:2] == baseline[:2]
                                               and alternative[2] + self.config.improvement_margin < baseline[2]):
            self.changes += 1
            return best, best != original
        return original, False
