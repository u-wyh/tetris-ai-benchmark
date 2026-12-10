# Tetris AI Benchmark

一套可复现的俄罗斯方块 AI 评测平台。浏览器版实现正式游戏规则，Python 提供训练和评测环境。项目使用固定种子对比启发式搜索、PPO、行为克隆（BC）和混合策略的长期生存与得分。

[论文 PDF](https://github.com/u-wyh/tetris-ai-benchmark/blob/12140adf2ca415055fe9090c7860454f606a2e91/reports/paper/paper.pdf) · [实验报告与数据](reports/README.md) · [训练与评测复现](docs/reproduction.md)

## 快速开始

在仓库根目录启动静态网页，只需 Python 3，无需安装训练依赖：

```bash
python3 -m http.server 8080 --bind 127.0.0.1 --directory tetris-game
```

打开 [本地游戏](http://127.0.0.1:8080/)，可手动游玩，或选择 V1 Adapter、V2 Hold-only、V2 Beam-8。输入固定 Seed 后点击“重新开始”，可用同一开局比较策略。

PPO 30M、BC Champion 和 Hybrid B12 需要本地冻结模型与 Python 推理服务。模型 SHA-256 和环境要求见 [v1.0.0 发布清单](reports/releases/v1.0.0.md)，服务启动方法见 [网页说明](tetris-game/README.md)。

## 展示一次可复现的对比

在浏览器输入同一个 Seed，分别用 V2 Hold-only 和 V2 Beam-8 开始游戏。记录分数、消行和游戏结束状态，查看相同开局下不同策略如何选择。完整评测使用固定种子集合和块数上限，数据字段与复现入口见 [实验报告索引](reports/README.md)。

## 评测规则

- JavaScript 与 Python 共享 1840 个 Action ID 和合法落点语义。每个动作执行一个方块的完整合法落点，可包含 Hold。
- Gymnasium 环境提供固定 237 维观测和 1840 位动作掩码。强化学习奖励与正式游戏得分分别记录。
- 评测使用预设种子和块数上限。触顶局按右截断记录，可在论文数据中区分实际出局与触顶。

## 仓库导航

| 位置 | 内容 |
| --- | --- |
| [tetris-game/](tetris-game/) | 浏览器规则参考实现与演示 |
| [training/tetris_core/](training/tetris_core/) · [training/env/](training/env/) | Python 规则核心与 Gymnasium 环境 |
| [training/evaluation/](training/evaluation/) · [configs/](configs/) | 评测入口、固定种子和训练预设 |
| [scripts/](scripts/) · [复现手册](docs/reproduction.md) | 训练、断点恢复和复现实验 |
| [tests/](tests/) | 网页、规则一致性和训练测试 |
| [reports/](reports/README.md) · [OPERATIONS.md](OPERATIONS.md) | 实验数据、论文和运行记录 |

## 验证规则实现

以下命令需要 Python 3.12 和 Node.js 24，可直接在新检出中运行。GitHub Actions 运行同一组测试。

```bash
node --test tests/*.test.cjs
python3 -m unittest discover -s tests/parity -v
```

环境、模型训练和恢复测试需要安装 [Python 依赖](requirements.txt)。CUDA 安装与训练入口见 [复现手册](docs/reproduction.md)，漏洞报告方式见 [安全政策](SECURITY.md)。
