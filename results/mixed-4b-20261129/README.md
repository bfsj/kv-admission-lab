# 把在途输出与分块输入放进同一个 GPU 步

Qwen3-4B 在一张 RTX 4090 上处理同一批 96 条中文工单。每步总共能算 128 个 token。原调度选中等待中的输入后，该步专门算输入；实验调度先让已经开始回答的请求各生成一步，用余量读新输入。同一条长输入可以跨多个 GPU 步，其间继续向已有请求发出 token。这个安排能改善过载时的等待，同时改变同批计算形状。以下分别衡量等待和输出一致性。[实现及启用方法](../../docs/mixed-prefill.md)

## 过载时四种组合的结果

按照 seed 17 生成一条固定轨迹，以 36 请求/秒、每批 8 条到达。stock 是上游的准入方式，guarded 在准入时考虑在途请求即将增长的 KV 页。每组实验都使用 16 个 KV 页、每页 256 个 token、最多 16 条同批序列。四种组合各用另一条 16 请求轨迹预热一次，然后按不同先后顺序跑四轮。总共 1,536 条正式请求观测，输入来自同样的 96 条工单。[输入轨迹](data/trace.jsonl) · [环境与源码指纹](data/environment.json) · [预热记录](data/warmup.jsonl)

表中先逐轮统计，再取四个轮次的中位数。TTFT 从计划到达到第一个输出 token 返回服务控制进程；ITL 是每条请求相邻两次输出的间隔，P95 汇总同轮全部间隔。吞吐分母为整轮实际经过时间。一个达标请求须同时满足 TTFT ≤250 ms 且每个输出间隔 ≤100 ms。

| 准入与调度 | 首 token P95（ms） | 输出间隔 P95（ms） | 完成请求/秒 | 输出 token/秒 | 每轮达标 |
|---|---:|---:|---:|---:|---:|
| stock，原调度 | 12,626 | 176.09 | 5.56 | 116.22 | 0/96 |
| stock，混合调度 | 7,503 | 36.34 | 8.12 | 169.84 | 2/96 |
| guarded，原调度 | 12,714 | 177.10 | 5.52 | 115.43 | 0/96 |
| guarded，混合调度 | 7,539 | 36.61 | 8.03 | 167.98 | 2/96 |

同轮相减后，stock 的首 token P95 缩短中位 **5,058 ms**（四轮缩短 4,738–5,632 ms），guarded 缩短 **5,175 ms**（4,994–5,447 ms）。输出间隔 P95 分别缩短 139.20 和 140.49 ms，输出吞吐分别增加 53.11 和 53.47 token/秒。两种准入之间，首 token P95 改善量的差中差范围为 −708 至 +400 ms，符号跨轮变化；尚无稳定的额外叠加收益。即使开启混合调度，36 请求/秒的输入仍显著超过这套配置的完成速率。[逐轮审计与配对差](data/audit-summary.json) · [逐请求时间戳和 token](data/cases.jsonl)

首轮 stock 混合调度实际执行 215 个混合批，合计 1,155 个 decode token 和 24,684 个 prefill token；181 次 prefill 只算完了部分上下文，单步最多 128 个 token。该轮还出现 4 次抢占和 569 个重算 token。针对单个长输入如何影响另外九人的时间线，见[逐步插入对照](../nine-streams-4b-20261129/README.md)。

## 贪心输出能否逐条复现

**自由生成。** 给每条工单建立独立参考，每生成一个 token 都从头重算其完整真实上下文。按完整输出序列逐条比较，每轮、两种准入下均得到下表结果。一个位置改变后，后续生成已经看到不同的历史，所以后面分叉的个数不能直接当作调度错误数。[独立参考与前五候选分数](data/reference.jsonl) · [独立审计程序](../../checks/check_mixed_study.py)

| 比较对象 | 完整序列一致 |
|---|---:|
| 原调度与逐步完整重算 | 76/96 |
| 混合调度与逐步完整重算 | 78/96 |
| 混合调度与同轮原调度 | 79/96 |

**固定历史。** 另用五条构造输入，先写入一个 256-token 完整前缀页，再让两条请求持续输出，插入一条 646-token 可复用前缀的请求和一条 310-token 的冷请求。每个可输出位置比较两方分数后，强制送入同一参考 token，再检查下一步。完整重算使用独立预留的页，避免覆盖参与调度的数据。四种配置均在首次接纳热请求时命中 256 个 token。[诊断入口](../../experiments/mixed_logits_audit.py) · [每步选批、缓存位置与分数](logits-window/logits.jsonl)

每个配置比较 41 个输出位置。两种准入的原调度均为 41/41；两种准入的混合调度均为 40/41，其中 16 个位置发生在实际混合批。唯一分叉均发生在请求 1 的第 5 个输出，参考选 token 220、混合路径选 11995，两者在参考侧并列最高，分数都是 19.125。这次可以把分叉定位到同一历史的一次并列选择。96 条自由生成工单中的所有分叉仍缺逐例归因。**建议保持显式启用**，特别是调用方依赖逐 token 完全重现时。[诊断汇总](logits-window/summary.json)

## 运行和复核

Qulab 正式目录为 `/data/optics/JD/SN/mixed-engine-WsTGR94y`，模型为 `/data/optics/JD/SN/models/Qwen3-4B`，BF16，固定 nano-vLLM 提交 `bb823b3e06983d71485a8e1f23715ebd87d98ef8`。16 组正式观测在物理 GPU 2 上执行，固定历史诊断另在物理 GPU 0 上执行。各窗口开跑前 15 个样本连续利用率为零、无可见计算进程，测试期间未采到组外计算进程。正式负载窗口最大采样间隔 1.21 秒；间隔内出现又退出的活动仍可能漏记。这些数据适用于该模型、单卡和固定输入，四轮波动范围不能当作置信区间。[实际命令](monitor-result.json) · [GPU 采样](gpu.jsonl) · [固定历史命令](logits-window/monitor-result.json) · [固定历史 GPU 采样](logits-window/gpu.jsonl)

在仓库根目录可用标准库复算结果。Qulab 的上游兼容、调度和流式服务相关回归共 32 项通过。[回归记录](regression.log) · [17 项服务器文件校验和](remote-sha256.txt)

```sh
python -B -m checks.check_mixed_study results/mixed-4b-20261129/data
python -B results/mixed-4b-20261129/verify_logits.py
```

真实 GPU 复跑使用[环境与启动步骤](../../docs/mixed-prefill.md)。固定历史诊断需另建一个空目录，在同一软件环境执行下列命令，`KV_REPO` 和 `MODEL` 分别为仓库和权重绝对路径。

```sh
export PYTHONPATH="$KV_REPO${PYTHONPATH:+:$PYTHONPATH}"
python -B -m experiments.gpu_watch --device 0 -- python -B -m experiments.mixed_logits_audit --model "$MODEL" --out logits.jsonl
```
