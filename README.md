# MiniCPM · Ascend 推理优化

[English](README_EN.md) · [优化过程](docs/optimization.md) · [复现指南](docs/reproduce.md) · [MMLU 结果](results/accuracy.json)

在单张 Ascend 910B2C 上，用 InfiniLM 运行 MiniCPM-V-2_6 的 BF16 文本推理。项目从一次 KV Cache 写入的性能分析出发，覆盖 InfiniOps 算子分发、NineToothed 编译器后端和 AscendC 多核实现。

![八组吞吐量相对原始基准的比值，左右两侧刻度不同](assets/throughput.svg)

## 关键结果

| 对比范围 | 实测结果 |
|---|---|
| 原始实现 → NT-V4，B=16，输入和输出各 1024 | Prefill 从 2,469.64 增至 16,665.20 token/s，约 **6.75×** |
| 混合版 V3 → NT-V4，T=16384 | KV 写入从 196.769 降至 168.685 μs，耗时下降 **14.27%** |
| 混合版 V3 → NT-V4，B=16，输入 1024 | 两组 Prefill 吞吐量分别增加 0.63% 和 0.86% |
| 完整 MMLU，57 个学科 | 两版均答对 **8,350 / 14,042**，准确率 59.4645%，逐题解析结果一致 |

原始基准与 NT-V4 在不同日期各测一次。6.75× 包含各阶段累积改进。相对 V3，B=1、输入输出均为 1024 时 Prefill 下降 4.12%。这些单次测量不足以证明整模型在所有场景都有稳定收益。

## 执行路径与性能分析

![NineToothed 编译流程和 InfiniOps 运行时分发](assets/architecture.svg)

![正式 Prefill 的 KV 写入任务数和累计设备耗时](assets/profiling.svg)

## 从哪里开始

- [InfiniOps 补丁](patches/infiniops/) 展示从逐 Token 更新到混合分发、融合写入的改动。
- [NineToothed 后端补丁](patches/ninetoothed/ninetoothed-ssa.patch) 包含 SSA 访存识别、运行时检查和 AscendC 代码生成。
- [真机测试](benchmarks/ninetoothed/test_rows.py) 覆盖行拷贝、交换读写配对、转置拒绝及回退。
- [原始基准](results/baseline.csv)、[端到端对比](results/points.csv)、[单算子对比](results/micro.csv)、[逐学科结果](results/subjects.csv) 可直接查看。

仅核对已收录的结果时，在仓库根目录执行下列命令，无需 NPU。

```bash
python3 scripts/check_results.py
python3 scripts/plot.py
```

项目以补丁和实验记录发布。依赖版本和上游许可见 [来源说明](NOTICE.md)。
