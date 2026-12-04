# 实验报告与数据

- [v1.0.0 发布清单](releases/v1.0.0.md)记录冻结策略、模型校验和独立种子结果。
- [论文与逐局数据](https://github.com/u-wyh/tetris-ai-benchmark/blob/12140adf2ca415055fe9090c7860454f606a2e91/reports/paper/README.md)比较 BC Champion、PPO 30M、Hybrid B12 和 V2 Hold-only，附有统计方法与复算步骤。
- [2026-11-28 项目评估](https://github.com/u-wyh/tetris-ai-benchmark/blob/12140adf2ca415055fe9090c7860454f606a2e91/reports/project_status_20261128.md)汇总长局结果、学生 PPO 对照和当时的网页服务状态。

## 实验归档

| 位置 | 内容 |
| --- | --- |
| [experiments/](experiments/) | 学习策略、混合策略与前瞻搜索的对照结果 |
| [traditional_v1/](traditional_v1/) · [traditional_v2/](traditional_v2/README.md) | 传统策略基准 |
| [traditional_longlife/](https://github.com/u-wyh/tetris-ai-benchmark/blob/12140adf2ca415055fe9090c7860454f606a2e91/reports/traditional_longlife/README.md) | 传统策略长局协议与数据 |
| [performance/](performance/) · [cuda/](cuda/) | 计算资源与训练、评测吞吐量 |
| [parity/](parity/) · [env/](env/) · [transaction/](transaction/) | 规则、训练环境和事务恢复验证 |

训练命令与运行记录见[复现手册](../docs/reproduction.md)和[操作日志](../OPERATIONS.md)。
