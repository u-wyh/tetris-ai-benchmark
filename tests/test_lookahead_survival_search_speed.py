"""Check parity of the survival search's faster placement evaluation."""

import pytest

from scripts.lookahead_survival_search import BoardOccupancy, SurvivalSearch
from training.candidate_features import board_features, candidate_board
from training.evaluation.fast_legal import _branch, get_legal_placements
from training.tetris_core.core import TetrisCore
from training.tetris_core.pieces import TYPES, collides, make_piece


@pytest.fixture
def search():
    # These methods are independent of the two frozen policy weights.
    planner = SurvivalSearch.__new__(SurvivalSearch)
    planner.board_features = board_features
    planner.candidate_board = candidate_board
    planner.collides = collides
    planner.spawns = [(kind, make_piece(kind)) for kind in TYPES]
    planner.placement_branch = _branch
    return planner


@pytest.mark.parametrize("case", ["low", "clear", "high", "lock_out"])
def test_fast_placement_cost_matches_reference(search, case):
    board = [[None] * 10 for _ in range(20)]
    cells = [dict(x=x, y=y) for x, y in ((3, 18), (3, 19), (4, 18), (4, 19))]
    if case == "low":
        board[17][3] = "I"
        board[12][1] = "T"
    elif case == "clear":
        board[19] = [None if x in (3, 4) else "I" for x in range(10)]
    elif case == "high":
        board[0][4] = "T"
        board[2][8] = "I"
    else:
        cells = [dict(x=x, y=y - 20) for x, y in ((3, 18), (3, 19), (4, 18), (4, 19))]

    after, cleared, lock_out = candidate_board(board, cells)
    expected = (*search.board_cost(after), cleared, lock_out)
    assert search.placement_cost(board, BoardOccupancy(board), cells) == expected


def test_placement_cache_respects_hold_and_pose(search):
    core = TetrisCore(42)
    core.current = make_piece("I")
    core.hold = None
    occupancy = BoardOccupancy(core.board)
    cache = {}

    def compare_to_reference():
        public = core.get_public_observation()
        if not public["next"] and public["hold"] is None:
            public["holdAvailable"] = False
        assert search.placements(core, occupancy, cache) == get_legal_placements(public)

    compare_to_reference()
    other = "I" if core.queue[0] != "I" else "Z"
    core.queue[0] = other
    compare_to_reference()
    core.hold = "L"
    compare_to_reference()
    core.hold_used = True
    compare_to_reference()
    core.hold_used = False
    core.current.update(x=0, y=5)
    compare_to_reference()
    core.queue.clear()
    core.hold = None
    compare_to_reference()
