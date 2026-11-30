#!/usr/bin/env bash
set -euo pipefail

run=runs/lookahead_bc_long_20261128
source_checkout=/home/wyh/projects/tetris-ai-benchmark-long-validation
campaign_run=runs/student_ppo_three_day_20261127
campaign=tetris-ppo-three-day-20261127.service
runner=scripts/compare_lookahead_bc_long.py
queue_script=scripts/run_lookahead_bc_long_20261128.sh
service_config=configs/systemd/tetris-lookahead-bc-long-20261128.service
report=reports/experiments/lookahead_bc_long_20261128.json
branch=codex/hardware-safe-autonomy
deadline=$(date -d "$(jq -r .deadline "$campaign_run/window.json")" +%s)

idle() {
    local state
    state=$(systemctl --user show "$1" -p ActiveState --value)
    [[ "$state" == inactive || "$state" == failed ]]
}
operation() {
    printf '\n- %s：%s。证据：`%s/`。\n' "$(TZ=Asia/Shanghai date '+%Y-%m-%dT%H:%M:%S%:z')" "$1" "$run" >> OPERATIONS.md
}
stop_requested() {
    if [[ -f "$run/STOP" ]]; then
        operation 'Lookahead 与 BC 长局评测已暂停，已保存的对局可继续'
        exit 0
    fi
}
compute_ready() {
    idle "$campaign" || return 1
    local phase
    phase=$(jq -r .phase "$campaign_run/status.json")
    if [[ "$phase" != finished ]] && (( $(date +%s) < deadline )); then
        return 1
    fi
    [[ -z "$(systemctl --user list-units 'tetris-guard-*.service' --state=running --no-legend --no-pager)" ]]
}

if [[ ! -s "$run/report.json" ]]; then
    until compute_ready; do
        stop_requested
        sleep 30
    done
    stop_requested
    operation '资源空闲，启动 Lookahead 与 BC 的 16 组 200K 续评'
    attempt="$run/guard_$(date +%s)"
    if ! .venv/bin/python scripts/resource_guard.py --output "$attempt" --seconds 64800 -- \
        .venv/bin/python "$runner" "$source_checkout" "$run"; then
        stop_requested
        operation 'Lookahead 与 BC 长局续评中断，保留检查点，等待系统服务重试'
        exit 1
    fi
fi

until idle tetris-ppo-night-review-20261128.service &&
      idle tetris-ppo-kl08-audit-publish-20261128.service &&
      idle tetris-project-review-publish-20261128.service; do
    sleep 30
done

test "$(git branch --show-current)" = "$branch"
jq -e '.protocol.extension_cap == 200000 and (.pairs | length) == 16' "$run/report.json" > /dev/null
if [[ ! -e "$report" ]]; then
    install -m 0644 "$run/report.json" "$report"
    operation "Lookahead 与 BC 的 16 组 200K 续评完成，逐局和得分分解已归档到 $report"
fi
cmp -s "$run/report.json" "$report"
files=("$runner" "$queue_script" "$service_config" "$report")
if ! git diff --quiet HEAD -- "${files[@]}" || ! git cat-file -e "HEAD:$report" 2>/dev/null; then
    if .venv/bin/python - "$run" <<'PY'
from pathlib import Path
import subprocess
import sys

run = sys.argv[1]
base = subprocess.check_output(["git", "show", "HEAD:OPERATIONS.md"]).decode()
current = Path("OPERATIONS.md").read_text()
appended = [line for line in current[len(base):].splitlines() if line.strip()]
sys.exit(not (current.startswith(base) and appended and all(run in line for line in appended)))
PY
    then
        files+=(OPERATIONS.md)
    fi
    git add -- "${files[@]}"
    git diff --cached --check -- "${files[@]}"
    git commit --only -m 'Compare extended Lookahead and BC survival and scoring' -- "${files[@]}"
fi
git push origin "HEAD:refs/heads/$branch"
git log -1 --format=%H -- "$report" > "$run/published_commit.txt"
