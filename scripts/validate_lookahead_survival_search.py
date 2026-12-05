"""Screen recovery search and confirm qualifying versions on new million-piece games."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import fcntl
import json
from multiprocessing import get_context
from pathlib import Path

from compare_lookahead_bc_long import WORKERS, check_space, open_study
from diagnose_lookahead_e_survival import CHECKPOINT_INTERVAL, branch
from evaluate_lookahead_survival_search import SearchStudy
from lookahead_survival_search import SearchConfig
from resource_guard import now, write_json


SCREEN_CAP = 200_000
FINAL_CAP = 1_000_000
MODES = ("bc", "lookahead_e", "search")
CONFIGURATIONS = (
    ("default", SearchConfig(), tuple(range(3487214300, 3487214308))),
    ("wider", SearchConfig(trigger_height=7, root_candidates=7, branch_candidates=5,
                           beam_width=3, improvement_margin=4.0), tuple(range(3487214310, 3487214318))),
)
MIN_SURVIVAL_RATIO = 0.99
MIN_ORIGINAL_SHARED_SCORE_RATIO = 0.98


def initialize_worker(checkout, output):
    global worker_study
    worker_study, _ = open_study(checkout, output)
    worker_study.init(worker_study.IDENTITY)


def play(folder, checkpoints, seed, mode, cap, final_cap, config):
    from training.tetris_core.core import TetrisCore

    check_space(folder)
    result = folder / f"{mode}_{seed}.json"
    if result.exists():
        return
    study = SearchStudy(worker_study, config) if mode == "search" else worker_study
    row = branch(study, TetrisCore(seed), seed, 0, mode, horizon=final_cap, stop_after=cap,
                 checkpoint=checkpoints / f"{mode}_{seed}.pkl")
    write_json(result, row)


def read_row(folder, seed, mode, cap):
    row = json.loads((folder / f"{mode}_{seed}.json").read_text())
    if (len(row["scores"]) != row["pieces"] + 1 or row["scores"][-1] != row["score"]
            or not 0 < row["pieces"] <= cap or (row["pieces"] < cap and not row["game_over"])):
        raise RuntimeError(f"Invalid {mode} game for seed {seed}")
    return row


def evaluate_stage(pool, output, root, seeds, cap, final_cap, config, references=None):
    folder = root / str(cap)
    folder.mkdir(parents=True, exist_ok=True)
    checkpoints = root / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    modes_to_run = MODES if references is None else ("search",)
    report = root / f"report_{cap}.json"
    if report.exists():
        return json.loads(report.read_text())
    futures = [pool.submit(play, folder, checkpoints, seed, mode, cap, final_cap, config)
               for seed in seeds for mode in modes_to_run]
    for completed, future in enumerate(as_completed(futures), start=1):
        future.result()
        write_json(output / "progress.json", dict(at=now(), stage=root.name, cap=cap,
                                                  completed=completed, total=len(futures)))
    pairs = []
    for seed in seeds:
        rows = {mode: read_row(folder if mode in modes_to_run else references, seed, mode, cap) for mode in MODES}
        candidate = rows["search"]
        shared = {}
        for mode in ("bc", "lookahead_e"):
            pieces = min(candidate["pieces"], rows[mode]["pieces"])
            shared[mode] = dict(pieces=pieces, search=candidate["scores"][pieces],
                                reference=rows[mode]["scores"][pieces])
        for row in rows.values():
            row.pop("scores")
            row["capped"] = row["pieces"] == cap and not row["game_over"]
        pairs.append(dict(seed=seed, shared=shared, **rows))
    totals = {mode: {metric: sum(row[mode][metric] for row in pairs)
                     for metric in ("pieces", "game_over", "capped", "score")} for mode in MODES}
    comparisons = {}
    for mode in ("bc", "lookahead_e"):
        shared = [pair["shared"][mode] for pair in pairs]
        ref_score = sum(row["reference"] for row in shared)
        comparisons[mode] = dict(shared_score_ratio=sum(row["search"] for row in shared) / ref_score,
                                 whole_score_ratio=totals["search"]["score"] / totals[mode]["score"],
                                 pieces_ratio=totals["search"]["pieces"] / totals[mode]["pieces"])
    checks = dict(
        no_additional_deaths=totals["search"]["game_over"] <= min(totals[m]["game_over"] for m in ("bc", "lookahead_e")),
        survival_near_bc=comparisons["bc"]["pieces_ratio"] >= MIN_SURVIVAL_RATIO,
        shared_score_above_bc=comparisons["bc"]["shared_score_ratio"] > 1,
        whole_score_above_bc=comparisons["bc"]["whole_score_ratio"] > 1,
        shared_score_retained=comparisons["lookahead_e"]["shared_score_ratio"] >= MIN_ORIGINAL_SHARED_SCORE_RATIO,
    )
    summary = dict(at=now(), cap=cap, config=asdict(config), totals=totals, comparisons=comparisons,
                   checks=checks, passed=all(checks.values()), pairs=pairs)
    write_json(report, summary)
    return summary


def run(checkout, screening, output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "validation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_space(output)
        study, _ = open_study(checkout, output)
        archived_report = screening / "report_200000.json"
        archived = json.loads(archived_report.read_text())
        screening_pairs = sorted(archived["pairs"], key=lambda row: (not row["recovery"]["game_over"], row["seed"]))
        screen_seeds = tuple(row["seed"] for row in screening_pairs)
        if archived["evaluated_cap"] != SCREEN_CAP or sorted(screen_seeds) != sorted(archived["protocol"]["seeds"]):
            raise RuntimeError("The archived screening cohort is incomplete")
        references = screening / str(SCREEN_CAP)
        reference_hashes = {}
        for pair in archived["pairs"]:
            for mode in ("bc", "lookahead_e"):
                row = read_row(references, pair["seed"], mode, SCREEN_CAP)
                if any(row[key] != pair[mode][key] for key in ("pieces", "game_over", "score")):
                    raise RuntimeError("Screening reference differs from its archived report")
                name = f"{mode}_{pair['seed']}.json"
                reference_hashes[name] = study.digest(references / name)
        protocol = dict(source_protocol_sha256=study.IDENTITY,
                        screening_report_sha256=study.digest(archived_report), screening_reference_hashes=reference_hashes,
                        screening_seeds=list(screen_seeds), screening_cap=SCREEN_CAP, final_cap=FINAL_CAP,
                        variants=[dict(name=name, config=asdict(cfg), confirmation_seeds=list(seeds))
                                  for name, cfg, seeds in CONFIGURATIONS], checkpoint_interval=CHECKPOINT_INTERVAL,
                        minimum_mean_survival_vs_bc=MIN_SURVIVAL_RATIO,
                        minimum_equal_length_score_vs_original=MIN_ORIGINAL_SHARED_SCORE_RATIO,
                        sources={name: study.digest(Path(__file__).with_name(name)) for name in
                                 (Path(__file__).name, "lookahead_survival_search.py", "diagnose_lookahead_e_survival.py")})
        manifest = output / "protocol.json"
        if manifest.exists() and json.loads(manifest.read_text()) != protocol:
            raise RuntimeError("The saved validation protocol differs")
        if not manifest.exists():
            write_json(manifest, protocol)
        attempts = []
        with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn"), initializer=initialize_worker,
                                 initargs=(checkout, output)) as pool:
            for name, config, seeds in CONFIGURATIONS:
                screened = evaluate_stage(pool, output, output / f"screen_{name}", screen_seeds,
                                          SCREEN_CAP, SCREEN_CAP, config, references=references)
                attempt = dict(variant=name, screen=screened)
                attempts.append(attempt)
                if not screened["passed"]:
                    continue
                stage_root = output / f"confirm_{name}"
                preliminary = evaluate_stage(pool, output, stage_root, seeds, SCREEN_CAP, FINAL_CAP, config)
                attempt["confirmation_200k"] = preliminary
                if not preliminary["passed"]:
                    continue
                final = evaluate_stage(pool, output, stage_root, seeds, FINAL_CAP, FINAL_CAP, config)
                attempt["confirmation_1m"] = final
                if final["passed"]:
                    break
        passed = any(attempt.get("confirmation_1m", {}).get("passed", False) for attempt in attempts)
        write_json(output / "report.json", dict(at=now(), protocol=protocol, passed=passed, attempts=attempts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "screening", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(*(getattr(args, name).resolve() for name in ("checkout", "screening", "output")))


if __name__ == "__main__":
    main()
