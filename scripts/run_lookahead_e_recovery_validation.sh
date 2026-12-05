#!/usr/bin/env bash
set -euo pipefail

run=/media/wyh/u/tetris-ai-benchmark-runs/lookahead_e_survival_20261204/fresh_20k
checkout=/home/wyh/projects/tetris-ai-benchmark-long-validation
report=reports/experiments/lookahead_e_recovery_fresh_20261204.json
branch=codex/hardware-safe-autonomy
profile=configs/lookahead_million_resources.json
games=4
cap=20000
seconds=14400
args=()
if [[ "$#" == 1 && "$1" == --million ]]; then
    run=/media/wyh/u/tetris-ai-benchmark-runs/lookahead_e_survival_20261204/fresh_million
    report=reports/experiments/lookahead_e_recovery_million_20261204.json
    games=8
    cap=1000000
    seconds=432000
    args=(--million)
elif [[ "$#" != 0 ]]; then
    exit 2
fi

thermal_ready() {
    PYTHONPATH="$PWD/scripts" .venv/bin/python - "$profile" <<'PY'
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

until [[ -d "$run" ]]; do
    sleep 30
done

if [[ ! -s "$run/report.json" ]]; then
    until [[ -z "$(systemctl --user list-units 'tetris-guard-*.service' --state=running --no-legend --no-pager)" ]] && thermal_ready; do
        [[ ! -f "$run/STOP" ]] || exit 0
        sleep 30
    done
    [[ ! -f "$run/STOP" ]] || exit 0
    .venv/bin/python scripts/resource_guard.py --profile "$profile" \
        --output "$run/guard_$(date +%s)" --seconds "$seconds" -- \
        .venv/bin/python scripts/validate_lookahead_e_recovery.py "$checkout" "$run" "${args[@]}"
fi

test "$(git branch --show-current)" = "$branch"
jq -e --argjson games "$games" --argjson cap "$cap" \
    '(.pairs | length) == $games and .protocol.cap == $cap' "$run/report.json" >/dev/null
files=("$report")
if [[ "$cap" == 1000000 ]]; then
    intermediate=reports/experiments/lookahead_e_recovery_200k_20261204.json
    if [[ ! -e "$intermediate" ]]; then
        install -m 0644 "$run/report_200000.json" "$intermediate"
    fi
    cmp -s "$run/report_200000.json" "$intermediate"
    files+=("$intermediate")
fi
if [[ ! -e "$report" ]]; then
    install -m 0644 "$run/report.json" "$report"
    bc_recovery_ended_at=$(TZ=Asia/Shanghai date '+%Y-%m-%dT%H:%M:%S%:z')
    printf '\n- %s：Lookahead E 恢复切换规则的 %s 个新种子对照完成，落块上限 %s。证据：`%s`。\n' \
        "$bc_recovery_ended_at" "$games" "$cap" "$report" >> OPERATIONS.md
fi
cmp -s "$run/report.json" "$report"
if ! git cat-file -e "HEAD:$report" 2>/dev/null; then
    git add -- "${files[@]}"
    git diff --cached --check -- "${files[@]}"
    git commit --only -m 'Archive the new-seed Lookahead E recovery comparison' -- "${files[@]}"
fi
git diff --quiet HEAD -- "${files[@]}"
if git ls-remote --exit-code --heads origin "refs/heads/$branch" >/dev/null; then
    git push origin "HEAD:refs/heads/$branch"
    git log -1 --format=%H -- "$report" > "$run/published_commit.txt"
else
    remote_status=$?
    if [[ "$remote_status" != 2 ]]; then
        exit "$remote_status"
    fi
    git log -1 --format=%H -- "$report" > "$run/local_commit.txt"
    printf 'Archived locally because the remote experiment branch has been retired.\n'
fi
