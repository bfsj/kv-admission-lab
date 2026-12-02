# Decode 优先的混合 Prefill

同一个副本、同一个调度步，先为已有输出的请求各安排一个 decode token，再用剩余 token 预算处理等待中的 prompt。一个没处理完的 prompt 保留原页表。其完整 KV 页在本步执行结束后才按前缀哈希公开复用；只有完成整个上下文后才向请求追加采样 token。预算耗尽时，未调度到的 decode 下一步优先。

## 调度和执行入口

上游版本为 nano-vLLM `bb823b3e06983d71485a8e1f23715ebd87d98ef8`。调度扩展位于本仓库，无需修改上游工作树。原有 stock 和 guarded 两种接纳策略均可使用混合调度。

- `MeasuredScheduler(config, guarded, chunk_budget=None)` 默认调用上游调度。显式设置正整数 `chunk_budget` 时，prefill 和 decode 共用该步预算，同时受序列数上限约束。
- `batch, prefill = scheduler.schedule()` 返回的 `prefill` 表示整批模型执行路径。混合批使用一次 paged varlen 前向。实际 decode 行排在批首，查询长度为 1，各行历史从自己的 KV 页读取；`seq.is_prefill` 表示单行角色。纯 decode 使用原有 decode kernel。
- `DecodeQuery` 适配上游 IPC 的单 token decode 载荷与 varlen 接口的绝对切片，原来的服务与基准均使用 `conn.send((batch, prefill))`。每次计算结束后调用上游 `postprocess` 发布完整页和更新已计算长度。
- `replay(..., rows=rows, chunk_budget=128, record_times=True)` 记录调度步中混合行数的相关计数，以及相对回放起点的每 token 到达毫秒数。`python -m experiments.replica_bench` 可传 `--chunk-budget 128` 手动启用；正式配对比较用下方独立研究入口。

## 真实单卡对照与复核

按[仓库 README](../README.md)配置 Linux、已固定的 nano-vLLM 和 FlashAttention，并准备 Qwen3-4B 权重。以下命令在实验仓库根目录执行，环境已激活。选择物理设备编号，替换模型路径。监控目录必须是新目录。[本次实测的吞吐、输出差异与原始记录](../results/mixed-4b-20261129/README.md)

```bash
repo="$PWD"
model=/path/to/Qwen3-4B
export PYTHONPATH="$repo:$repo/../nano-vllm-pinned${PYTHONPATH:+:$PYTHONPATH}"
run_dir=$(mktemp -d)
cd "$run_dir"
python -m experiments.gpu_watch --device 2 -- python -m experiments.mixed_study \
  --model "$model" --count 96 --references 96 --rate 36 --pages 16 --budget 128 --seed 17 --out study
python -m checks.check_mixed_study study
```

四轮各测 stock/guarded × 原调度/混合调度，轮换四臂执行顺序。两种调度的总 token 预算相同。独立参考对指定请求的每一步重算完整前缀，保存参考 token 与前五个 logits。单独的 GPU 监控按物理 UUID 绑定，在基线和运行期间记录利用率与可见计算进程。两次采样间出现并消失的活动可能漏记。

`study/audit-summary.json` 保留各臂每轮延迟、吞吐、输出对照及采样覆盖，并按同轮次计算 mixed − 原调度的配对差。交互项进一步计算 guarded 的配对差减 stock 的配对差。毫秒差小于零表示延迟缩短，吞吐差大于零表示吞吐提高。TTFT 从计划到达到该请求首个 token 返回，ITL P95 汇总全部相邻 token 间隔，goodput 同时检查每个请求的 TTFT ≤ 250 ms 和该请求的每个 ITL ≤ 100 ms。

审计逐条比较完整生成序列，也列出首个不同位置的参考分数。若同轮原策略早已偏离独立参考上下文，后续两执行臂的差异只报告 token 值。报告中的 logits 均由逐步完整重算采集。

```bash
python -B -m unittest -v tests.test_check_mixed_study
CUDA_VISIBLE_DEVICES='' python -B -m unittest -v tests.test_chunked_prefill tests.test_replica tests.test_studies tests.test_stream
```
