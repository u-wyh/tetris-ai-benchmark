#!/usr/bin/env bash
set -euo pipefail

run=/media/wyh/u/tetris-ai-benchmark-runs/lookahead_e_survival_20261204/fresh_20k
checkout=/home/wyh/projects/tetris-ai-benchmark-long-validation
report=reports/experiments/lookahead_e_recovery_fresh_20261204.json
branch=codex/hardware-safe-autonomy

if [[ ! -s "$run/report.json" ]]; then
    until [[ -z "$(systemctl --user list-units 'tetris-guard-*.service' --state=running --no-legend --no-pager)" ]]; do
        sleep 30
    done
    .venv/bin/python scripts/resource_guard.py --profile configs/lookahead_million_resources.json \
        --output "$run/guard_$(date +%s)" --seconds 14400 -- \
        .venv/bin/python scripts/validate_lookahead_e_recovery.py "$checkout" "$run"
fi

test "$(git branch --show-current)" = "$branch"
jq -e '(.pairs | length) == 4 and .protocol.cap == 20000' "$run/report.json" >/dev/null
if [[ ! -e "$report" ]]; then
    install -m 0644 "$run/report.json" "$report"
    bc_recovery_ended_at=$(TZ=Asia/Shanghai date '+%Y-%m-%dT%H:%M:%S%:z')
    printf '\n- %s：Lookahead E 恢复切换规则的 4 个新种子短程对照完成。证据：`%s`。\n' "$bc_recovery_ended_at" "$report" >> OPERATIONS.md
fi
cmp -s "$run/report.json" "$report"
if ! git cat-file -e "HEAD:$report" 2>/dev/null; then
    git add -- "$report"
    git diff --cached --check -- "$report"
    git commit --only -m 'Archive the new-seed Lookahead E recovery comparison' -- "$report"
fi
git diff --quiet HEAD -- "$report"
git push origin "HEAD:refs/heads/$branch"
