# 复现指南

## 离线核对

在仓库根目录运行 `python3 scripts/check_results.py` 和 `python3 scripts/plot.py`。仅依赖 Python 标准库。表中 B、I、O 分别为批大小、输入长度、输出长度，P、D 表示 Prefill 和 Decode 吞吐量，T 表示本次调用的 Token 总数。

## 910B2C 实验环境

以下命令面向已经能运行 InfiniLM 文本基准的 Linux 环境。原实验使用 CANN 9.2.1、Python 3.12、PyTorch 2.10.0、torch_npu 2.10.0.post7、Transformers 4.57.6。需已安装 CCEC、CMake、Ninja、GNU patch、Git 和项目依赖。版本见 [来源说明](../NOTICE.md)。

- 仓库根目录需要本机 env.sh，负责加载 CANN、激活 Python 环境，并设置 ROOT 为当前作品集绝对路径，INFINI_ROOT 为原 InfiniRT/InfiniOps 安装前缀，以及 ASCEND_HOME_PATH、PYTHONPATH 和 LD_LIBRARY_PATH。
- 根目录下挂载已有的 InfiniLM 构建树、json-3.12.0、ready/MiniCPM-V-2_6 和 datasets。若上游版本依赖旧绑定名，需在 compat 提供从 infinicore 到 infinilm._core 的映射。
- 使用两份干净的上游源码，InfiniOps 须含初始化完成的 ops-transformer。准备脚本只修改 build 中的副本。下方路径需替换为本机实际位置。

```bash
bash scripts/prepare.sh /path/to/InfiniOps /path/to/NineToothed
bash scripts/build.sh
source env.sh
export PYTHONPATH="$ROOT/build/nt-ssa/src:$PYTHONPATH"
bash scripts/kv-nt4.sh python benchmarks/reshape_and_cache_flash/check_hybrid.py
bash scripts/kv-nt4.sh python benchmarks/reshape_and_cache_flash/hybrid.py --modes strided --repeat 60
(cd benchmarks/ninetoothed && python test_rows.py --compile && python test_rows.py --device)
(cd results/nt-stages && LD_LIBRARY_PATH="$ROOT/install-hybrid/lib64:$LD_LIBRARY_PATH" python ../../benchmarks/ninetoothed/verify.py)
bash scripts/points-nt4.sh
```

verify.py 用原混合版作对照，该步骤另需在 LD_LIBRARY_PATH 首位放置已安装 V3 的 lib64。V3 使用前三份 InfiniOps 补丁构建。测试依赖原始 C++ 接口，须保持 ABI 一致。模型脚本通过 ldd 检查 NT-V4 库加载路径。

## 正确性

准备 datasets/mmlu.parquet 和原评测脚本需要的 Arrow 缓存，含 cais___mmlu/professional_law/test.arrow。运行 `bash scripts/evaluate.sh`，新结果写入 results/nt-stages，若分组目录已存在则停止以避免复用旧结果。若另备有原始 logs/mmlu-full 和 logs/mmlu.csv，可运行 `python scripts/audit_mmlu.py` 逐题复核。公开目录不含逐题日志、模型或测试集。

本仓库整理时验证了离线数据和补丁应用。设备数据来自原实验环境，整理后的新目录未执行完整的设备重跑。

运行 `python3 scripts/figures.py` 可重新生成架构图与性能分析图。修改分发策略时同步更新脚本中的架构节点。性能分析图从 results/profile-early.csv 与 results/profile.csv 读取正式 Prefill 数据，两段横轴刻度不同。
