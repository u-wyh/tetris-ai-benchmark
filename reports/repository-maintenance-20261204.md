# GitHub 仓库整理记录

2026-12-04（北京时间）检查时，远端默认分支为 `main`，设有 16 个分支。`codex/hardware-safe-autonomy` 基于 `main`，领先 214 个提交并包含当前评测工作。`research/autonomous-rl` 与 `codex/balanced-ppo-reward` 指向同一提交 `4e78bdf`。About 的描述、主页链接和 Topics 均为空，GitHub Pages 尚未启用。

- [项目首页](../README.md)提供本地演示与仓库导航，[复现手册](../docs/reproduction.md)保留原有训练和评测命令，[实验报告索引](README.md)提供论文及逐局数据入口。
- [CI](../.github/workflows/ci.yml)使用 GitHub 托管 runner 和只读仓库权限。外部 Actions 固定到已核对的完整提交 SHA，checkout 不向测试步骤保留凭据。运行范围为网页测试和规则一致性测试。
- [Dependabot](../.github/dependabot.yml)配置为每周检查 Actions 更新。[安全政策](../SECURITY.md)提供私密披露说明。GitHub 会从默认分支读取 Dependabot 配置与安全政策。

## About 与仓库级设置

已填写描述 “Reproducible Tetris AI benchmark with a browser rules reference, Gymnasium environment, and seeded evaluations of search and reinforcement learning agents.” Topics 为 `tetris`、`benchmark`、`reinforcement-learning`、`gymnasium`、`behavior-cloning`、`heuristic-search`。仓库暂无可确认的公开演示主页，About 的 Website 字段留空。

- Actions 已开启仓库级完整提交 SHA 固定要求。默认 `GITHUB_TOKEN` 原为只读，GitHub Actions 审批 PR 的权限原为关闭，本次读回确认两项设置。
- 私密漏洞报告、Dependabot 依赖漏洞告警和安全更新已开启。Secret Scanning 和 Push Protection 原已开启，本次读回确认。

## 验证

Node.js 24.18.0 的 68 项网页测试通过。Python 3.12.3 的 6 项一致性测试通过，其中逐步校验覆盖 29 个场景、273 个快照。静态首页及其 6 个资源均返回 HTTP 200。Actionlint 1.7.12 和本次 Markdown 相对链接检查通过。

从提交 `eafa0f9` 的干净检出复跑了同一组测试。该提交在 [GitHub 托管 runner 的首轮 CI](https://github.com/u-wyh/tetris-ai-benchmark/actions/runs/47254540370) 通过。
