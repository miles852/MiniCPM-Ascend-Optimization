# MiniCPM inference on Ascend 910B2C

[中文](README.md) · [Benchmarks](results/) · [Backend patch](patches/ninetoothed/ninetoothed-ssa.patch)

This project traces a KV cache write bottleneck in InfiniLM and implements batched writes, token-count dispatch, multi-block DMA and double buffering on Ascend. The NineToothed extension checks SSA stores and tensor layouts before emitting guarded row copies.

![Throughput ratios](assets/throughput.svg)

At batch 16 with 1,024 input and 1,024 output tokens, prefill reached 16,665.20 tokens/s versus 2,469.64 originally. This 6.75× ratio includes all optimizations. Against the stronger V3 baseline, the same point gained 0.86%, while batch 1 lost 4.12%. Each model configuration was measured once. Baseline and final runs took place on different days.

Both original and NT-V4 runs scored 8,350/14,042 on MMLU with a one-token generation limit. All parsed predictions matched. The generic SSA path was tested separately on device.

## Execution and profiling

![Build and runtime dispatch](assets/architecture.svg)

![KV write tasks during prefill](assets/profiling.svg)

Run `python3 scripts/check_results.py` to validate the published tables offline. Device runs require the upstream software stack and model weights described in [reproduction notes](docs/reproduce.md).
