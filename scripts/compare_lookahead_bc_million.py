"""Continue the verified 200K Lookahead/BC games to a one-million-piece cap."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
from multiprocessing import get_context
from pathlib import Path

from compare_lookahead_bc_long import POLICIES, WORKERS, check_space, load_pair, open_study, summarize
from resource_guard import now, write_json
from resume_lookahead_long_validation import ARCHIVE, result_path


PARENT_CAP = 200_000
CAP = 1_000_000
CHECKPOINT_INTERVAL = 10_000


def link_directory(target, source):
    if target.is_symlink() and target.resolve() == source:
        return
    target.symlink_to(source, target_is_directory=True)


def evaluator_layout(parent, output):
    # The historical runner names its input and output slots 100k and 200k.
    layout = output / "frozen_evaluator"
    slots = layout / "evaluation"
    slots.mkdir(parents=True, exist_ok=True)
    results = output / "evaluation" / "1000k"
    results.mkdir(parents=True, exist_ok=True)
    link_directory(slots / "100k", parent / "evaluation" / "200k")
    link_directory(slots / "200k", results)
    return layout


def retain_action_codes(arrays, trace, action, index):
    if trace is None:
        arrays["codes"][index] = [-1, -1, -1, -1, action, 0, 0, 0, 0]
        return
    arrays["codes"][index] = [
        trace["student_action"], trace["bc_action"], trace["geometry_action"], trace["clear_action"],
        action, trace["nominal_depth"], len(trace["roots"]), int(trace["override"]),
        int(action not in (trace["student_action"], trace["bc_action"])),
    ]


def configure_worker(checkout, output, layout):
    global worker_study
    worker_study, _ = open_study(checkout, output)
    worker_study.RUN = layout
    worker_study.MAIN_CAP = PARENT_CAP
    worker_study.CHECKPOINT_INTERVAL = CHECKPOINT_INTERVAL

    def retained_arrays(cap):
        np = worker_study.np
        return dict(scores=np.zeros(cap + 1, np.int64), lines=np.zeros(cap + 1, np.int32),
                    latencies_ms=np.zeros(cap, np.float64), codes=np.full((cap, 9), -1, np.int16))

    # Preserve scores, actions, and snapshots while omitting dense branch diagnostics.
    worker_study.arrays = retained_arrays
    worker_study.compact = retain_action_codes
    worker_study.init(worker_study.IDENTITY)


def extend_game(policy, seed, cap):
    return worker_study.game(policy, seed, cap, "200k")


def evaluate(checkout, parent, parent_report, output, preflight):
    for source in (parent, checkout / ARCHIVE):
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise RuntimeError("Output must be separate from each historical archive")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "comparison.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_space(output)
        study, original_protocol = open_study(checkout, output)
        baseline = json.loads(parent_report.read_text())
        seals = baseline["protocol"]
        seeds = original_protocol["groups"]["extension"]
        if (tuple(seals["policies"]), seals["seeds"], seals["extension_cap"], seals["source_protocol_sha256"]) != (
                POLICIES, seeds, PARENT_CAP, study.IDENTITY):
            raise RuntimeError("Unexpected sealed 200K protocol")
        parents = [load_pair(study, parent, seed, PARENT_CAP) for seed in seeds]
        if parents != baseline["pairs"]:
            raise RuntimeError("200K results or endpoint artifacts differ from the published report")
        protocol = dict(source_protocol_sha256=study.IDENTITY, source_checkout=original_protocol["git"],
                        parent_report_sha256=study.digest(parent_report), policies=list(POLICIES), seeds=seeds,
                        parent_cap=PARENT_CAP, extension_cap=CAP, checkpoint_interval=CHECKPOINT_INTERVAL,
                        workers=WORKERS, retained_arrays=["scores", "lines", "latencies_ms", "codes"])
        manifest = output / "protocol.json"
        if manifest.exists() and json.loads(manifest.read_text()) != protocol:
            raise RuntimeError("The saved continuation protocol differs")
        if not manifest.exists():
            write_json(manifest, protocol)
        layout = evaluator_layout(parent, output)
        if preflight:
            print(f"Verified {len(parents)} published 200K pairs and sealed the 1M protocol", flush=True)
            return
        total = len(seeds) * len(POLICIES)
        with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn"), initializer=configure_worker,
                                 initargs=(checkout, output, layout)) as pool:
            tasks = [pool.submit(extend_game, policy, seed, CAP) for seed in seeds for policy in POLICIES]
            for completed, result in enumerate(as_completed(tasks), start=1):
                result.result()
                write_json(output / "progress.json", dict(at=now(), completed=completed, total=total))
        pairs = [load_pair(study, output, seed, CAP) for seed in seeds]
        for pair, previous in zip(pairs, parents, strict=True):
            for policy in POLICIES:
                result = study.read_record(result_path(output, "1000k", policy, pair["seed"]))
                if result["parent_100k_result_sha256"] != previous[policy]["result_sha256"]:
                    raise RuntimeError("A 1M result has a different continuation parent")
        write_json(output / "report.json", dict(
            at=now(), protocol=protocol, baseline_200k=baseline["extension_200k"],
            extension_1m=summarize(pairs, CAP), pairs=pairs,
            scope="Continuation of the 16 original paired starts. Earlier deaths are retained, "
                  "1M caps are right-censored, and no new independent seeds are used.",
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("parent_report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    evaluate(args.checkout.resolve(), args.parent.resolve(), args.parent_report.resolve(),
             args.output.resolve(), args.preflight)


if __name__ == "__main__":
    main()
