# GitHub 仓库整理记录

2026-12-04（北京时间）检查时，远端默认分支为 `main`，设有 16 个分支。`codex/hardware-safe-autonomy` 基于 `main`，领先 214 个提交并包含当前评测工作。`research/autonomous-rl` 与 `codex/balanced-ppo-reward` 指向同一提交 `4e78bdf`。About 的描述、主页链接和 Topics 均为空，GitHub Pages 尚未启用。

- [项目首页](../README.md)提供本地演示与仓库导航，[复现手册](../docs/reproduction.md)保留原有训练和评测命令，[实验报告索引](README.md)提供论文及逐局数据入口。
- [CI](../.github/workflows/ci.yml)使用 GitHub 托管 runner 和只读仓库权限。外部 Actions 固定到已核对的完整提交 SHA，checkout 不向测试步骤保留凭据。运行范围为网页测试和规则一致性测试。
- [Dependabot](../.github/dependabot.yml)配置为每周检查 Actions 更新。[安全政策](../SECURITY.md)提供私密披露说明。GitHub 会从默认分支读取 Dependabot 配置与安全政策。

## About 与仓库级设置

About 描述已改为「可复现的俄罗斯方块 AI 评测平台，提供浏览器规则参考实现和 Gymnasium 训练环境，用固定种子比较启发式搜索、强化学习与行为克隆策略。」Topics 为 `tetris`、`benchmark`、`reinforcement-learning`、`gymnasium`、`behavior-cloning`、`heuristic-search`。仓库暂无可确认的公开演示主页，About 的 Website 字段留空。

- Actions 已开启仓库级完整提交 SHA 固定要求。默认 `GITHUB_TOKEN` 原为只读，GitHub Actions 审批 PR 的权限原为关闭，本次读回确认两项设置。
- 私密漏洞报告、Dependabot 依赖漏洞告警和安全更新已开启。Secret Scanning 和 Push Protection 原已开启，本次读回确认。

## 验证

Node.js 24.18.0 的 68 项网页测试通过。Python 3.12.3 的 6 项一致性测试通过，其中逐步校验覆盖 29 个场景、273 个快照。静态首页及其 6 个资源均返回 HTTP 200。Actionlint 1.7.12 和本次 Markdown 相对链接检查通过。

从提交 `eafa0f9` 的干净检出复跑了同一组测试。该提交在 [GitHub 托管 runner 的首轮 CI](https://github.com/u-wyh/tetris-ai-benchmark/actions/runs/47254540370) 通过。

## 远端分支清单

2026-12-04T11:10:37+08:00 核对 GitHub 远端，分支数为 17。默认分支是 `main`，当前研发分支是 `codex/hardware-safe-autonomy`。第 17 条分支由 Dependabot 安全更新创建，关联 [PR #1](https://github.com/u-wyh/tetris-ai-benchmark/pull/1)。该 PR 是当时唯一的开放 PR。下表是其余 14 条历史分支的提交 SHA，可用于按提交恢复分支。11 条历史分支已被另一个分支完整包含，3 条分支含有独有提交。

| 分支 | 提交 SHA | 包含此提交的分支 |
| --- | --- | --- |
| `codex/balanced-ppo-reward` | `4e78bdf87d9fd76eb8bb7c6eacaf0d904ac6edfb` | `codex/hardware-safe-autonomy` |
| `research/autonomous-rl` | `4e78bdf87d9fd76eb8bb7c6eacaf0d904ac6edfb` | `codex/hardware-safe-autonomy` |
| `codex/bc-recovery-sequence` | `7f967423178173e6c04666486cca6c2480a27354` | `codex/lookahead-long-validation` |
| `codex/bc-score-rl` | `09a2b8c6a442710085b38360420f636d75c9b4fc` | `codex/lookahead-long-validation` |
| `codex/bc-sequence-safety` | `231b018231fd6ef2fba293089de2c087009ca66d` | `codex/lookahead-long-validation` |
| `codex/bc-sequence-transfer` | `75b82888bd77095e25ac4ea238aae7658805a328` | `codex/lookahead-long-validation` |
| `codex/lookahead-ablation` | `fe134e29f3b9da6a51cef9b98213a9662ef42900` | `codex/lookahead-long-validation` |
| `codex/model-based-planning` | `a3bfc0276f338b3af8978c73bba86f8ef3129e69` | `codex/lookahead-long-validation` |
| `codex/ppo-branch-throughput` | `5e7483b31c6b7208261fe3495ec25709282bd304` | `codex/lookahead-long-validation` |
| `codex/ppo-transition-cf` | `6fa0214980e424f51fce5d7f7323479f9c88b752` | `codex/lookahead-long-validation` |
| `codex/public-lookahead-web` | `9cc78115e0f745140db9fc2360f8b0b564510b4d` | `codex/lookahead-long-validation` |
| `codex/legal-placement-collision-cache` | `4917c6767abf4be1c5ff0d77babac76fd024e070` | 分支有独有提交，需要保留引用 |
| `codex/lookahead-long-validation` | `6ff47101d08778ebb8621dd8def23f949da7d557` | 分支有独有提交，需要保留引用 |
| `codex/ppo-counterfactual-resume-identity` | `8f51b7b35a6ef159b4b3256ccab03f4204513415` | 分支有独有提交，需要保留引用 |

## 分支清理结果

2026-12-04T11:17:19+08:00 经确认执行一次原子推送，创建以下三个归档标签并删除清单中的 14 条历史远端分支。

| 归档标签 | 提交 SHA |
| --- | --- |
| `archive/legal-placement-collision-cache` | `4917c6767abf4be1c5ff0d77babac76fd024e070` |
| `archive/lookahead-long-validation` | `6ff47101d08778ebb8621dd8def23f949da7d557` |
| `archive/ppo-counterfactual-resume-identity` | `8f51b7b35a6ef159b4b3256ccab03f4204513415` |

`git ls-remote` 和 GitHub API 读回确认只剩 `main`、`codex/hardware-safe-autonomy` 与 `dependabot/pip/torch-2.12.1cpu`。默认分支是 `main`，[PR #1](https://github.com/u-wyh/tetris-ai-benchmark/pull/1) 仍开放。逐一验证 14 个旧分支的末端提交，均可从保留分支或归档标签到达。

## 主线整理

文档、CI 和安全政策单独同步到 `main`。研发提交保存在[研发归档](https://github.com/u-wyh/tetris-ai-benchmark/tree/archive/hardware-safe-autonomy-20261204)，顶端提交为 `12140adf2ca415055fe9090c7860454f606a2e91`。主线的研究资料入口直接指向归档中的对应文件。

`main` 上的 68 项网页测试与 6 项一致性测试通过，[GitHub CI](https://github.com/u-wyh/tetris-ai-benchmark/actions/runs/47258655666) 结果为成功。2026-12-04T11:24:25+08:00 创建 `archive/hardware-safe-autonomy-20261204` 并删除研发远端分支。GitHub API 确认只剩长期分支 `main` 和 [Dependabot PR #1](https://github.com/u-wyh/tetris-ai-benchmark/pull/1) 的临时分支；此前 14 个历史分支的末端提交经新一轮核对均仍可恢复。

## 主分支保护

2026-12-04T14:18:56+08:00 为 `main` 启用分支保护，禁止强制推送与删除，并对管理员执行同一规则。GitHub API 读回 `protected=true`、`allow_force_pushes=false`、`allow_deletions=false`、`enforce_admins=true`。
