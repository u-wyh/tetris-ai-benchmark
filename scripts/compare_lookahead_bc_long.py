"""Extend the frozen Lookahead E and BC pairs and decompose their score difference."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
from multiprocessing import get_context
from pathlib import Path
import shutil
from statistics import mean, quantiles

from resource_guard import now, write_json
from resume_lookahead_long_validation import ARCHIVE, load_frozen_study, result_path


POLICIES = ("BC", "E")
MILESTONES = (10_000, 50_000, 100_000, 200_000, 500_000, 1_000_000)
WORKERS = 2


def check_space(output):
    if (output / "STOP").exists():
        raise RuntimeError("Comparison STOP marker is present")
    if shutil.disk_usage(output).free < 8 * 1024**3:
        raise RuntimeError("Free disk below 8 GiB")


def open_study(checkout, output):
    study = load_frozen_study(checkout)
    source = checkout / ARCHIVE / "protocol.json"
    protocol = study.read_record(source)
    study.IDENTITY = hashlib.sha256(source.read_bytes()).hexdigest()
    study.RUN = output
    study.guard = lambda: check_space(output)
    return study, protocol


def prepare_parents(study, archive, output, seeds, cap):
    for seed in seeds:
        for policy in POLICIES:
            original = result_path(archive, "100k", policy, seed)
            study.completed(original, policy, seed, cap)
            destination = result_path(output, "100k", policy, seed)
            destination.parent.mkdir(parents=True, exist_ok=True)
            for suffix in (".end.pkl", ".npz", ".json"):
                source, target = original.with_suffix(suffix), destination.with_suffix(suffix)
                if target.is_symlink() and target.resolve() == source.resolve():
                    continue
                target.symlink_to(source)


def load_pair(study, output, seed, cap):
    rows, scores = {}, {}
    label = f"{cap // 1000}k"
    for policy in POLICIES:
        path = result_path(output, label, policy, seed)
        row = study.completed(path, policy, seed, cap)
        rows[policy] = {key: row[key] for key in ("pieces", "game_over", "capped", "score",
                                                 "snapshot_sha256", "artifact_sha256", "wall_seconds")}
        rows[policy]["result_sha256"] = study.digest(path)
        with study.np.load(path.with_suffix(".npz")) as data:
            scores[policy] = data["scores"]
        rows[policy]["milestone_scores"] = {
            str(n): int(scores[policy][n]) if n <= row["pieces"] else None
            for n in MILESTONES if n <= cap
        }
    shared = min(row["pieces"] for row in rows.values())
    for policy, row in rows.items():
        row["shared_score"] = int(scores[policy][shared])
        row["extra_score"] = row["score"] - row["shared_score"]
    return dict(seed=seed, shared_pieces=shared, **rows)


def summarize(pairs, cap):
    by_policy = {policy: [pair[policy] for pair in pairs] for policy in POLICIES}
    summary = {}
    for policy, rows in by_policy.items():
        pieces = [row["pieces"] for row in rows]
        summary[policy] = dict(mean_pieces=mean(pieces), p10_pieces=quantiles(pieces, n=10, method="inclusive")[0],
                               deaths=sum(row["game_over"] for row in rows), capped=sum(row["capped"] for row in rows),
                               early_under_20k=sum(row["game_over"] and row["pieces"] < 20_000 for row in rows),
                               mean_total_score=mean(row["score"] for row in rows),
                               mean_shared_score=mean(row["shared_score"] for row in rows),
                               mean_extra_score=mean(row["extra_score"] for row in rows))
    bc, planner = summary["BC"], summary["E"]
    summary.update(
        shared_score_ratio=planner["mean_shared_score"] / bc["mean_shared_score"],
        shared_score_wins=sum(pair["E"]["shared_score"] > pair["BC"]["shared_score"] for pair in pairs),
        total_score_ratio=planner["mean_total_score"] / bc["mean_total_score"],
        mean_total_score_delta=planner["mean_total_score"] - bc["mean_total_score"],
        mean_shared_score_delta=planner["mean_shared_score"] - bc["mean_shared_score"],
        mean_extra_score_delta=planner["mean_extra_score"] - bc["mean_extra_score"],
        cap=cap,
    )
    return summary


def initialize_worker(checkout, output):
    global worker_study
    worker_study, _ = open_study(checkout, output)
    worker_study.init(worker_study.IDENTITY)


def extend_game(policy, seed, cap):
    return worker_study.game(policy, seed, cap, "200k")


def evaluate(checkout, output, preflight):
    archive = checkout / ARCHIVE
    output.mkdir(parents=True, exist_ok=True)
    if output.is_relative_to(archive) or archive.is_relative_to(output):
        raise RuntimeError("Output must be separate from the historical archive")
    with (output / "comparison.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_space(output)
        study, protocol = open_study(checkout, output)
        seeds = protocol["groups"]["extension"]
        parent_cap, cap = protocol["main_cap"], protocol["extension_cap"]
        if len(seeds) != 16 or parent_cap != 100_000 or cap != 200_000:
            raise RuntimeError("Unexpected frozen continuation protocol")
        identity = dict(source_protocol_sha256=study.IDENTITY, source_checkout=protocol["git"],
                        seeds=seeds, policies=POLICIES, parent_cap=parent_cap, extension_cap=cap)
        prepare_parents(study, archive, output, seeds, parent_cap)
        parents = [load_pair(study, output, seed, parent_cap) for seed in seeds]
        baseline = dict(protocol=identity, summary=summarize(parents, parent_cap), pairs=parents)
        write_json(output / "baseline_100k.json", baseline)
        if preflight:
            print(baseline["summary"], flush=True)
            return
        completed = 0
        with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn"), initializer=initialize_worker,
                                 initargs=(checkout, output)) as pool:
            tasks = [pool.submit(extend_game, policy, seed, cap) for seed in seeds for policy in POLICIES]
            for result in as_completed(tasks):
                result.result()
                completed += 1
                write_json(output / "progress.json", dict(at=now(), completed=completed, total=len(tasks)))
        pairs = [load_pair(study, output, seed, cap) for seed in seeds]
        write_json(output / "report.json", dict(
            at=now(), protocol=identity, baseline_100k=baseline["summary"],
            extension_200k=summarize(pairs, cap), pairs=pairs,
            scope="Targeted comparison on the original 16 preassigned seeds. "
                  "The other variants and the full study's confirmation gate are outside this report.",
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    evaluate(args.checkout.resolve(), args.output.resolve(), args.preflight)


if __name__ == "__main__":
    main()
