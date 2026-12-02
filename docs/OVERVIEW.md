# 服务结构与调度配置

KV Admission Lab 在固定版本的 nano-vLLM 上运行模型。网关接收请求、分词并选择副本，各副本拥有独立的请求队列和 KV 页池。模型权重各加载一份，请求在选定的副本上完成生成。[HTTP 服务](../engine/stream_api.py) · [模型 worker](../engine/nano_worker.py)

## 一个请求的执行路径

1. `POST /generate` 接收提示词和输出上限。服务检查上下文长度、未完成请求数和副本健康状态。达到默认上限 128 个未完成请求时，新请求收到 HTTP 429。
2. 路由器按各健康副本的排队工作量选卡。估算新请求的输入开销时，它只检查首个完整前缀页。请求首次执行时究竟复用了哪些页，缓存实验会读取 worker 的页表并逐条核对。[路由实现](../experiments/replica_bench.py) · [页表核验](../checks/check_cache_factorial.py)
3. 调度器选择本步的序列，worker 执行模型前向。网关将生成的 token 写入 SSE 流。客户端断开时，排队请求可以立即释放；已经派发的请求须等本批次返回，再释放仍可能被 GPU 写入的页。[服务接口和故障行为](serving.md)

## 调度开关

| HTTP 服务配置 | 执行行为 |
| --- | --- |
| 默认 | 启用 guarded 准入和跨请求完整前缀页复用。prefill 与 decode 分步派发。 |
| `--chunk-budget 128` | 每步最多调度 128 个 token。先给能继续生成的请求分配 decode 位置，再用剩余预算处理新输入。 |
| `--disable-prefix-cache` | 关闭跨请求页复用。每条请求仍保留自身生成所需的 KV。 |

准入策略决定哪些请求能进场；步内预算决定已接纳请求如何分享一次 GPU 前向。缓存与调度的八轮对照使用普通准入，两条路径使用相同预算。HTTP 服务的默认配置单独验证。[混合批的构造](mixed-prefill.md) · [实际服务配置](../engine/stream_api.py) · [实验配置](../results/cache-v2/README.md)

## 实测与限制

在单张 RTX 4090 上运行 Qwen3-4B BF16，以每秒 36 个请求重放同一批 128 条工单。开启前缀复用、每步预算 128 token 时，各轮首 token 延迟 P95 的八轮中位数从 15.22 秒降到 8.65 秒，输出吞吐从 125.61 增至 187.17 token/s。计时从计划到达开始，到首 token 返回主机结束；模型预先加载，输入预先分词。[逐轮结果](../results/cache-v2-repeat/rounds.csv) · [计时与对照条件](../results/cache-v2-repeat/README.md)

混排会把部分等待转移给新请求。九流配对实验在第八个输出后插入一条 768-token 输入，其中 512 个 token 可复用。相对于不插入时，旧流下一次输出的额外等待从 67.67 降至 4.31 ms，新请求自身的首 token 延迟从 67.41 升至 101.46 ms。两组数值为四轮中位数。[九流原始对照](../results/cache-v2/README.md)

同一调度配置重复运行时，128 条工单的完整贪心输出均可复现。切换调度后，两条路径只有 101 条完整输出相同。分叉记录保留了两路首次选到不同 token 之前的共同历史、物理页号和候选分数；对要求逐 token 一致的调用方，混排不能作为等价替换。[逐工单核验](../results/output-consistency/README.md) · [跨卡路由、PD 与故障实验](V2.md)
