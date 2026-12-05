"""Replay sealed Lookahead E losses against the public survival search."""

import argparse
from dataclasses import asdict
import fcntl
import json
from pathlib import Path

from compare_lookahead_bc_long import check_space, open_study
from diagnose_lookahead_e_survival import HORIZON, WINDOW, branch, recover_snapshot
from lookahead_survival_search import SearchConfig, SurvivalSearch
from resource_guard import now, write_json


class SearchStudy:
    def __init__(self, study, config):
        self.study = study
        self.config = config
        self.planner = None

    def __getattr__(self, name):
        return getattr(self.study, name)

    def AblationController(self, student, bc, variant):
        self.planner = SurvivalSearch(self.study, self.config)
        return self.planner


def evaluate(checkout, archive, reference_report, output, config):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "search.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_space(output)
        study, _ = open_study(checkout, output)
        source = json.loads(reference_report.read_text())
        losses = [row for row in source["pairs"] if row["E"]["game_over"]]
        protocol = dict(source_protocol_sha256=study.IDENTITY, archive_report_sha256=study.digest(reference_report),
                        implementation_sha256=study.digest(Path(__file__).with_name("lookahead_survival_search.py")),
                        config=asdict(config), seeds=[row["seed"] for row in losses], horizon=HORIZON,
                        window_before_death=WINDOW)
        manifest = output / "protocol.json"
        if manifest.exists() and json.loads(manifest.read_text()) != protocol:
            raise RuntimeError("The saved survival-search protocol differs")
        if not manifest.exists():
            write_json(manifest, protocol)
        study.init(study.IDENTITY)
        candidate_study = SearchStudy(study, config)
        results = []
        for row in losses:
            seed = row["seed"]
            result_file = output / f"seed_{seed}.json"
            if result_file.exists():
                results.append(json.loads(result_file.read_text()))
                continue
            path = archive / "evaluation" / "1000k" / "E" / f"seed_{seed}.json"
            start_core, _, scores, _, ended = recover_snapshot(study, path, row, output)
            start = ended["pieces"] - WINDOW
            result = branch(candidate_study, start_core, seed, start, "survival_search")
            common = min(result["pieces"], WINDOW)
            result["shared_score"] = result.pop("scores")[common]
            result["searched"] = candidate_study.planner.search_count
            result["changed"] = candidate_study.planner.changes
            case = dict(seed=seed, start_pieces=start, original_death=ended["pieces"], shared_pieces=common,
                        original_shared_score=int(scores[common]) - int(scores[0]), candidate=result)
            write_json(result_file, case)
            results.append(case)
            print(seed, result["pieces"], result["game_over"], result["changed"], flush=True)
        write_json(output / "report.json", dict(at=now(), protocol=protocol, cases=results,
                   scope="Branches from three archived loss states. Whole-game survival requires a separate test."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "archive", "reference_report", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--trigger-height", type=int, default=SearchConfig().trigger_height)
    args = parser.parse_args()
    if not 1 <= args.trigger_height <= 20:
        parser.error("trigger height must be in 1..20")
    evaluate(*(getattr(args, name).resolve() for name in ("checkout", "archive", "reference_report", "output")),
             SearchConfig(trigger_height=args.trigger_height))


if __name__ == "__main__":
    main()
