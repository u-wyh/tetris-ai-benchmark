"""Compare the frozen policies and BC recovery switch on new ordinary starts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
from multiprocessing import get_context
from pathlib import Path
from statistics import quantiles

from compare_lookahead_bc_long import WORKERS, check_space, open_study
from diagnose_lookahead_e_survival import CHECKPOINT_INTERVAL, RECOVERY_HEIGHT, RECOVERY_HOLES, SWITCH_HEIGHT, branch
from resource_guard import now, write_json


SEEDS = (3487214100, 3487214101, 3487214102, 3487214103)
CAP = 20_000
MODES = ("lookahead_e", "bc", "recovery")
LONG_SEEDS = tuple(range(3487214200, 3487214208))
LONG_CAPS = (200_000, 1_000_000)


def initialize_worker(checkout, output):
    global worker_study
    worker_study, _ = open_study(checkout, output)
    worker_study.init(worker_study.IDENTITY)


def evaluate_game(folder, seed, mode, cap, final_cap, checkpoints):
    from training.tetris_core.core import TetrisCore

    path = folder / f"{mode}_{seed}.json"
    check_space(folder)
    if not path.is_file():
        checkpoint = None if checkpoints is None else checkpoints / f"{mode}_{seed}.pkl"
        result = branch(worker_study, TetrisCore(seed), seed, 0, mode, horizon=final_cap,
                        stop_after=cap, checkpoint=checkpoint)
        write_json(path, result)


def report_stage(folder, seeds, cap):
    pairs = []
    for seed in seeds:
        rows = {mode: json.loads((folder / f"{mode}_{seed}.json").read_text()) for mode in MODES}
        candidate = rows["recovery"]
        paired_scores = {}
        for reference in ("bc", "lookahead_e"):
            common = min(candidate["pieces"], rows[reference]["pieces"])
            paired_scores[reference] = dict(pieces=common, recovery=candidate["scores"][common],
                                            reference=rows[reference]["scores"][common])
        shared = min(row["pieces"] for row in rows.values())
        for row in rows.values():
            row["capped"] = row["pieces"] == cap and not row["game_over"]
            row["shared_score"] = row.pop("scores")[shared]
        pairs.append(dict(seed=seed, shared_pieces=shared, paired_scores=paired_scores, **rows))
    totals = {mode: {key: sum(row[mode][key] for row in pairs)
                     for key in ("pieces", "game_over", "capped", "score", "shared_score", "bc_steps")}
              for mode in MODES}
    comparisons = {}
    for reference in ("bc", "lookahead_e"):
        scores = [pair["paired_scores"][reference] for pair in pairs]
        paired_reference_score = sum(row["reference"] for row in scores)
        comparisons[reference] = dict(
            shared_score_ratio=sum(row["recovery"] for row in scores) / paired_reference_score
            if paired_reference_score else None,
            shared_score_wins=sum(row["recovery"] > row["reference"] for row in scores),
        )
    p10 = {mode: quantiles([row[mode]["pieces"] for row in pairs], n=10, method="inclusive")[0]
           for mode in MODES}
    return dict(pairs=pairs, totals=totals, comparisons=comparisons, survival_p10=p10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--million", action="store_true", help="Run 20万 then 100万 on eight distinct seeds")
    parser.add_argument("--preflight", action="store_true", help="Seal the protocol without playing")
    args = parser.parse_args()
    checkout, output = args.checkout.resolve(), args.output.resolve()
    seeds = LONG_SEEDS if args.million else SEEDS
    caps = LONG_CAPS if args.million else (CAP,)
    final_cap = caps[-1]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "validation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_space(output)
        study, _ = open_study(checkout, output)
        protocol = dict(seeds=list(seeds), cap=final_cap, stages=list(caps), modes=list(MODES),
                        source_protocol_sha256=study.IDENTITY,
                        validation_sha256=study.digest(Path(__file__).resolve()),
                        recovery_sha256=study.digest(Path(__file__).with_name("diagnose_lookahead_e_survival.py").resolve()),
                        switch_height=SWITCH_HEIGHT, recovery_height=RECOVERY_HEIGHT, recovery_holes=RECOVERY_HOLES,
                        checkpoint_interval=CHECKPOINT_INTERVAL if args.million else None)
        manifest = output / "protocol.json"
        if manifest.exists() and json.loads(manifest.read_text()) != protocol:
            raise RuntimeError("The existing new-seed protocol differs")
        if not manifest.exists():
            write_json(manifest, protocol)
        if args.preflight:
            return
        checkpoints = output / "checkpoints" if args.million else None
        if checkpoints is not None:
            checkpoints.mkdir(exist_ok=True)
        total = len(seeds) * len(MODES)
        with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn"), initializer=initialize_worker,
                                 initargs=(checkout, output)) as pool:
            for cap in caps:
                report_path = output / ("report.json" if cap == final_cap else f"report_{cap}.json")
                if report_path.is_file():
                    continue
                folder = output / str(cap) if args.million else output
                folder.mkdir(exist_ok=True)
                work = [pool.submit(evaluate_game, folder, seed, mode, cap, final_cap, checkpoints)
                        for seed in seeds for mode in MODES]
                for completed, result in enumerate(as_completed(work), start=1):
                    result.result()
                    write_json(output / "progress.json", dict(at=now(), cap=cap, completed=completed, total=total))
                write_json(report_path, dict(at=now(), protocol=protocol, evaluated_cap=cap,
                           scope="Ordinary starts on fixed new seeds. Reaching the cap is right-censored.",
                           **report_stage(folder, seeds, cap)))


if __name__ == "__main__":
    main()
