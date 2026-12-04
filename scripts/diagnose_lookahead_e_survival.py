"""Reconstruct the archived Lookahead E losses and test a BC recovery switch."""

import argparse
import copy
import fcntl
import json
from pathlib import Path

from compare_lookahead_bc_long import check_space, open_study
from resource_guard import now, write_json


WINDOW = 128
HORIZON = 512
SWITCH_HEIGHT = 10
RECOVERY_HEIGHT = 4
RECOVERY_HOLES = 2
CHECKPOINT_INTERVAL = 10_000


def board_height(board):
    return next((len(board) - index for index, row in enumerate(board)
                 if any(cell is not None for cell in row)), 0)


class RecoverySwitch:
    """Use BC while the public board is high, then return to the planner."""

    def __init__(self):
        self.active = False

    def use_bc(self, board, features):
        height = board_height(board)
        if height >= SWITCH_HEIGHT:
            self.active = True
        elif self.active and height <= RECOVERY_HEIGHT and features(board)[0] <= RECOVERY_HOLES:
            self.active = False
        return self.active


def replay_action(core, action, score, lines):
    from training.evaluation.fast_legal import BOUNDS
    from training.tetris_core.actions import decode_action
    from training.tetris_core.pieces import MATRICES, ROTATIONS

    if core.phase != "playing":
        raise RuntimeError("The archived trajectory continues after game over")
    pose = decode_action(int(action))
    if pose["hold"]:
        core._hold()
    if core.phase != "playing":
        raise RuntimeError("An archived hold action caused an unexpected game over")
    rotation = pose["rotation"]
    kind = core.current["type"]
    left, _, top, _ = BOUNDS[kind, rotation]
    core.current.update(x=pose["x"] - left, y=pose["y"] - top, rotation=ROTATIONS[rotation],
                        matrix=[list(row) for row in MATRICES[kind, rotation]])
    core._merge()
    # The archived official score includes the drop points earned along the legal path.
    drop = int(score) - core.score
    if core.lines != int(lines) or drop < 0 or drop > 46 or drop % 2:
        raise RuntimeError("Archived line or drop-score prefix differs")
    core.score = int(score)


def same_core(first, second):
    return (first.get_public_observation() == second.get_public_observation()
            and first.queue == second.queue and first.bag == second.bag
            and first.rng.state == second.rng.state and first.current == second.current
            and first.hold_used == second.hold_used)


def recover_snapshot(study, path, expected, output):
    from training.tetris_core.core import TetrisCore

    seed, count = expected["seed"], expected["E"]["pieces"]
    terminal = study.completed(path, "E", seed, 1_000_000)
    if (study.digest(path), terminal["artifact_sha256"], terminal["snapshot_sha256"]) != tuple(
            expected["E"][key] for key in ("result_sha256", "artifact_sha256", "snapshot_sha256")):
        raise RuntimeError("The million-piece loss does not match the published report")
    snapshot = study.read_blob(path.with_suffix(".end.pkl"))["env"]["core"]
    with study.np.load(path.with_suffix(".npz")) as arrays:
        actions = arrays["codes"][:, 4]
        scores, lines = arrays["scores"], arrays["lines"]
    core = TetrisCore(seed)
    start = count - WINDOW
    for index in range(start):
        if index % 10_000 == 0:
            check_space(output)
        replay_action(core, actions[index], scores[index + 1], lines[index + 1])
    before = copy.deepcopy(core)
    risk = []
    # Replay the exact archived actions through the official legal-path Core near the loss.
    for index in range(start, count):
        core.step(int(actions[index]))
        if core.score != int(scores[index + 1]) or core.lines != int(lines[index + 1]):
            raise RuntimeError("Official legal-path verification differs near the loss")
        risk.append(dict(pieces=index + 1, height=board_height(core.board), lines=core.lines))
    if not same_core(core, snapshot):
        raise RuntimeError("Replayed terminal board, pieces, or RNG differs from archive")
    return before, actions[start:], scores[start:], risk, terminal


def branch(study, before, seed, start, mode, archived_actions=None, archived_scores=None, horizon=HORIZON,
           checkpoint=None, stop_after=None):
    from training.candidate_features import board_features

    cap = start + horizon
    limit = cap if stop_after is None else start + stop_after
    if not start < limit <= cap:
        raise ValueError("Invalid branch stopping point")
    env = study.LongCandidateTetrisEnv(max_pieces=cap)
    env.reset(seed=seed)
    state = env.get_state()
    state.update(core=before, pieces=start)
    env.set_state(state)
    planner = study.AblationController(study.MODELS["A"], study.MODELS["BC"], "E")
    gate = RecoverySwitch()
    scores = [0]
    bc_steps, switches = 0, []
    identity = (seed, start, mode, cap)
    if checkpoint is not None and checkpoint.is_file():
        saved = study.read_blob(checkpoint)
        if saved["identity"] != identity:
            raise RuntimeError("Branch checkpoint identity differs")
        env.set_state(saved["env"])
        scores, bc_steps, switches = saved["scores"], saved["bc_steps"], saved["switches"]
        gate.active = saved["recovering"]
        if (env.pieces > limit or len(scores) != env.pieces - start + 1
                or scores[-1] != env.core.score - before.score):
            raise RuntimeError("Branch checkpoint scores or position differ")
    was_bc = bool(switches and switches[-1]["use_bc"])
    over = env.core.phase == "over"
    try:
        while env.pieces < limit and not over:
            observation, mask = env.get_observation(), env.action_masks()
            public = env.core.get_public_observation()
            use_bc = mode == "bc" or (mode == "recovery" and gate.use_bc(public["board"], board_features))
            if use_bc:
                action = study.fast_action(study.MODELS["BC"], observation, mask)
                bc_steps += 1
            else:
                action, _ = planner.decide(observation, mask, public)
            if use_bc != was_bc:
                switches.append(dict(pieces=env.pieces, height=board_height(public["board"]), use_bc=use_bc))
                was_bc = use_bc
            offset = env.pieces - start
            if not mask[action] or (archived_actions is not None and mode == "lookahead_e"
                                    and action != int(archived_actions[offset])):
                raise RuntimeError("Illegal action or original planner differed from the archive")
            _, _, over, capped, info = env.step(int(action))
            scores.append(int(info["score"]) - int(before.score))
            if archived_scores is not None and mode == "lookahead_e" and info["score"] != int(archived_scores[offset + 1]):
                raise RuntimeError("Original planner score differed from the archive")
            if checkpoint is not None and (over or env.pieces == limit
                                           or (env.pieces - start) % CHECKPOINT_INTERVAL == 0):
                study.guard()
                study.save_blob(checkpoint, dict(identity=identity, env=env.get_state(), scores=scores,
                                                  bc_steps=bc_steps, switches=switches, recovering=gate.active))
                write_json(checkpoint.with_suffix(".json"), dict(at=now(), pieces=env.pieces, mode=mode,
                                                                 seed=seed, game_over=bool(over)))
            if over or capped:
                break
        return dict(pieces=env.pieces - start, game_over=bool(over), score=scores[-1], scores=scores,
                    final_height=board_height(env.core.board), final_holes=board_features(env.core.board)[0],
                    bc_steps=bc_steps, switches=switches)
    finally:
        env.close()


def evaluate(checkout, archive, published, output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "diagnosis.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_space(output)
        study, _ = open_study(checkout, output)
        report = json.loads(published.read_text())
        losses = [pair for pair in report["pairs"] if pair["E"]["game_over"]]
        protocol = dict(archive_report_sha256=study.digest(published), source_protocol_sha256=study.IDENTITY,
                        script_sha256=study.digest(Path(__file__).resolve()), seeds=[p["seed"] for p in losses],
                        window_before_death=WINDOW, horizon=HORIZON, switch_height=SWITCH_HEIGHT,
                        recovery_height=RECOVERY_HEIGHT, recovery_holes=RECOVERY_HOLES)
        manifest = output / "protocol.json"
        if manifest.exists() and json.loads(manifest.read_text()) != protocol:
            raise RuntimeError("The saved diagnosis protocol differs")
        if not manifest.exists():
            write_json(manifest, protocol)
        study.init(study.IDENTITY)
        cases = []
        for pair in losses:
            check_space(output)
            seed = pair["seed"]
            result = output / f"seed_{seed}.json"
            if result.exists():
                cases.append(json.loads(result.read_text()))
                continue
            path = archive / "evaluation" / "1000k" / "E" / f"seed_{seed}.json"
            before, actions, scores, risk, ended = recover_snapshot(study, path, pair, output)
            start = ended["pieces"] - WINDOW
            branches = {mode: branch(study, before, seed, start, mode, actions, scores)
                        for mode in ("lookahead_e", "bc", "recovery")}
            common = min(row["pieces"] for row in branches.values())
            for row in branches.values():
                row["common_score"] = row.pop("scores")[common]
            original = branches["lookahead_e"]
            if original["pieces"] != WINDOW or not original["game_over"]:
                raise RuntimeError("The original loss differs from the archive")
            case = dict(seed=seed, start_pieces=start, death_pieces=ended["pieces"], common_pieces=common,
                        final_height=ended["final_height"], final_holes=ended["final_holes"],
                        lines_in_final_10=risk[-1]["lines"] - risk[-11]["lines"],
                        trajectory=risk, branches=branches)
            write_json(result, case)
            cases.append(case)
            print(seed, {mode: (row["pieces"], row["game_over"]) for mode, row in branches.items()}, flush=True)
        write_json(output / "report.json", dict(at=now(), protocol=protocol, cases=cases,
                   scope="Selected archived losses with identical starting board and RNG. "
                         "The finite replay horizon does not measure independent full-game survival."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "archive", "published", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    evaluate(*(getattr(args, name).resolve() for name in ("checkout", "archive", "published", "output")))


if __name__ == "__main__":
    main()
