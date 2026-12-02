#!/usr/bin/env bash
set -euo pipefail

run=runs/lookahead_bc_million_20261130
parent=runs/lookahead_bc_long_20261128
parent_report=reports/experiments/lookahead_bc_long_20261128.json
source_checkout=/home/wyh/projects/tetris-ai-benchmark-long-validation
report=reports/experiments/lookahead_bc_million_20261130.json
branch=codex/hardware-safe-autonomy
profile=configs/lookahead_million_resources.json

operation() {
    printf '\n- %s：%s。证据：`%s/`。\n' "$(TZ=Asia/Shanghai date '+%Y-%m-%dT%H:%M:%S%:z')" "$1" "$run" >> OPERATIONS.md
}

stop_requested() {
    if [[ -f "$run/STOP" ]]; then
        operation '百万块续评已暂停，保留可恢复检查点'
        exit 0
    fi
}

thermal_ready() {
    PYTHONPATH="$PWD/scripts" .venv/bin/python - "$profile" "$run/startup_temperature.json" <<'PY'
import json
from pathlib import Path
import subprocess
import sys

from resource_guard import now, read_telemetry, write_json

profile = json.loads(Path(sys.argv[1]).read_text())
limits = dict(cpu_c=profile["cpu_soft_c"] - 5, gpu_c=profile["gpu_soft_c"] - 5)
try:
    sample = read_telemetry(profile["require_gpu_telemetry"])
    temperatures = {key: sample[key] for key in limits}
    ready = all(temperatures[key] < limit for key, limit in limits.items())
    receipt = dict(at=sample["at"], ready=ready, temperatures=temperatures, limits=limits)
except (OSError, RuntimeError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
    ready = False
    receipt = dict(at=now(), ready=False, error=repr(exc), limits=limits)
write_json(Path(sys.argv[2]), receipt)
sys.exit(not ready)
PY
}

# A relocated work directory can be unavailable until its filesystem is mounted.
until [[ -d "$run" ]]; do
    sleep 30
done

if [[ ! -s "$run/report.json" ]]; then
    until [[ -z "$(systemctl --user list-units 'tetris-guard-*.service' --state=running --no-legend --no-pager)" ]] && thermal_ready; do
        stop_requested
        sleep 30
    done
    stop_requested
    attempt="$run/guard_$(date +%s)"
    operation '启动 Lookahead E 与 BC Champion 的 16 对百万块续评，沿用 20 万块终点'
    if ! .venv/bin/python scripts/resource_guard.py --profile "$profile" --output "$attempt" --seconds 432000 -- \
        .venv/bin/python scripts/compare_lookahead_bc_million.py "$source_checkout" "$parent" "$parent_report" "$run"; then
        stop_requested
        operation '百万块续评中断，保留检查点并等待用户服务重试'
        exit 1
    fi
fi

test "$(git branch --show-current)" = "$branch"
jq -e '.protocol.extension_cap == 1000000 and (.pairs | length) == 16' "$run/report.json" > /dev/null
if [[ ! -e "$report" ]]; then
    install -m 0644 "$run/report.json" "$report"
    operation "百万块续评完成，16 对逐局报告已归档到 $report"
fi
cmp -s "$run/report.json" "$report"
if ! git cat-file -e "HEAD:$report" 2>/dev/null; then
    git add -- "$report"
    git diff --cached --check -- "$report"
    git commit --only -m 'Archive the paired million-piece Lookahead and BC results' -- "$report"
fi
git diff --quiet HEAD -- "$report"
git push origin "HEAD:refs/heads/$branch"
git log -1 --format=%H -- "$report" > "$run/published_commit.txt"
