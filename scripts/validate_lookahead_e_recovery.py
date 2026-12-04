"""Compare the frozen policies and BC recovery switch on new ordinary starts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
from multiprocessing import get_context
from pathlib import Path

from compare_lookahead_bc_long import WORKERS, check_space, open_study
from diagnose_lookahead_e_survival import RECOVERY_HEIGHT, RECOVERY_HOLES, SWITCH_HEIGHT, branch
from resource_guard import now, write_json


SEEDS = (3487214100, 3487214101, 3487214102, 3487214103)
CAP = 20_000
MODES = ("lookahead_e", "bc", "recovery")


def initialize_worker(checkout, output):
    global worker_study
    worker_study, _ = open_study(checkout, output)
    worker_study.init(worker_study.IDENTITY)


def evaluate_game(output, seed, mode):
    from training.tetris_core.core import TetrisCore

    path = output / f"{mode}_{seed}.json"
    check_space(output)
    if not path.is_file():
        result = branch(worker_study, TetrisCore(seed), seed, 0, mode, horizon=CAP)
        write_json(path, result)
    return mode, seed, json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    checkout, output = args.checkout.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "validation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_space(output)
        study, _ = open_study(checkout, output)
        protocol = dict(seeds=list(SEEDS), cap=CAP, modes=list(MODES), source_protocol_sha256=study.IDENTITY,
                        validation_sha256=study.digest(Path(__file__).resolve()),
                        recovery_sha256=study.digest(Path(__file__).with_name("diagnose_lookahead_e_survival.py").resolve()),
                        switch_height=SWITCH_HEIGHT, recovery_height=RECOVERY_HEIGHT, recovery_holes=RECOVERY_HOLES)
        manifest = output / "protocol.json"
        if manifest.exists() and json.loads(manifest.read_text()) != protocol:
            raise RuntimeError("The existing new-seed protocol differs")
        if not manifest.exists():
            write_json(manifest, protocol)
        games = {seed: {} for seed in SEEDS}
        with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn"), initializer=initialize_worker,
                                 initargs=(checkout, output)) as pool:
            work = [pool.submit(evaluate_game, output, seed, mode) for seed in SEEDS for mode in MODES]
            for completed, result in enumerate(as_completed(work), start=1):
                mode, seed, row = result.result()
                games[seed][mode] = row
                write_json(output / "progress.json", dict(at=now(), completed=completed, total=len(work)))
        pairs = []
        for seed, rows in games.items():
            shared = min(row["pieces"] for row in rows.values())
            for row in rows.values():
                row["shared_score"] = row.pop("scores")[shared]
            pairs.append(dict(seed=seed, shared_pieces=shared, **rows))
        totals = {mode: {key: sum(row[mode][key] for row in pairs)
                         for key in ("pieces", "game_over", "score", "shared_score", "bc_steps")}
                  for mode in MODES}
        write_json(output / "report.json", dict(at=now(), protocol=protocol, pairs=pairs, totals=totals,
                    scope="Four ordinary starts with a 20K cap. This checks scoring and switch frequency, "
                          "and does not establish million-piece survival."))


if __name__ == "__main__":
    main()
