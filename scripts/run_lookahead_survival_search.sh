#!/usr/bin/env bash
set -euo pipefail

original=/home/wyh/projects/tetris-ai-benchmark
python="$original/.venv/bin/python"
checkout=/home/wyh/projects/tetris-ai-benchmark-long-validation
base=/media/wyh/u/tetris-ai-benchmark-runs
screen="$base/lookahead_e_survival_20261204/fresh_million"
run="$base/lookahead_survival_search_20261205/validation"
profile=configs/lookahead_million_resources.json
report=reports/experiments/lookahead_survival_search_20261205.json
branch=codex/lookahead-survival-search

operation() {
    printf '\n- %s：%s。证据：`%s/`。\n' "$(TZ=Asia/Shanghai date '+%Y-%m-%dT%H:%M:%S%:z')" "$1" "$run" >> OPERATIONS.md
}

ready() {
    [[ -z "$(systemctl --user list-units 'tetris-guard-*.service' --state=running --no-legend --no-pager)" ]] || return 1
    PYTHONPATH="$PWD/scripts" "$python" - "$profile" <<'PY'
import json
from pathlib import Path
import sys

from resource_guard import read_telemetry

profile = json.loads(Path(sys.argv[1]).read_text())
sample = read_telemetry(profile["require_gpu_telemetry"])
sys.exit(not (sample["cpu_c"] < profile["cpu_soft_c"] - 5 and
              sample["gpu_c"] < profile["gpu_soft_c"] - 5))
PY
}

until mountpoint -q /media/wyh/u; do
    sleep 30
done
mkdir -p "$run"

while [[ ! -s "$run/report.json" ]]; do
    until ready; do
        [[ ! -f "$run/STOP" ]] || exit 0
        sleep 30
    done
    [[ ! -f "$run/STOP" ]] || exit 0
    attempt="$run/guard_$(date +%s)"
    operation '启动或续跑 Lookahead 风险搜索验证'
    if "$python" scripts/resource_guard.py --profile "$profile" --output "$attempt" --seconds 604800 -- \
        "$python" scripts/validate_lookahead_survival_search.py "$checkout" "$screen" "$run"; then
        break
    fi
    [[ ! -f "$run/STOP" ]] || exit 0
    outcome=$(jq -r '.outcome' "$attempt/result.json")
    if [[ "$outcome" != stop:temperature && "$outcome" != time_budget ]]; then
        exit 1
    fi
    operation "风险搜索验证因 $outcome 中断，保留检查点等待恢复"
    sleep 60
done

test "$(git branch --show-current)" = "$branch"
if [[ ! -e "$report" ]]; then
    install -m 0644 "$run/report.json" "$report"
    operation "风险搜索验证已完成并生成 $report"
fi
cmp -s "$run/report.json" "$report"
if ! git cat-file -e "HEAD:$report" 2>/dev/null; then
    git add -- "$report" OPERATIONS.md
    git diff --cached --check -- "$report" OPERATIONS.md
    git commit --only -m 'Archive Lookahead survival search validation' -- "$report" OPERATIONS.md
fi
git diff --quiet HEAD -- "$report"
git push origin "HEAD:refs/heads/$branch"
git log -1 --format=%H -- "$report" > "$run/published_commit.txt"
