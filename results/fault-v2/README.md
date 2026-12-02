# 推理服务遇到 worker 退出、KV 页耗尽和网关重启

两张 RTX 4090 各运行一个完整的 Qwen3-4B BF16 副本。客户端通过真实 HTTP/SSE 连接收发数据，进程级故障只作用于探针自己创建的网关或 worker。三轮均观察到故障卡上的流明确结束，另一张卡继续生成；页池满时排队的请求在取消释放页后完成；网关重启后能重读客户端已收到的事件，两个副本分别接到了新请求。[HTTP 探针](../../experiments/fault_probe.py) · [实验网关和模型入口](../../experiments/fault_lab_gateway.py)

## 三种故障怎样注入、怎样对账

| 故障 | 操作和验收 | 双 GPU 三轮结果 |
|---|---|---|
| 一个 worker 被杀 | 两条请求分在两张卡，均已发出 token。通过实验网关持有的进程句柄终止第一个 worker。分别等故障流和健康流的终态，再发一条请求。 | 每轮故障流收到 SSE error，客户端从发出故障指令到读到错误用时 90.80、89.34、97.14 ms。另一条流三轮都完成 12 token，后续请求均完成 4 token。 |
| 健康卡 KV 页耗尽 | 780-token 输入用完健康 worker 四个 256-token 页，提交另一条请求。观测到可分配页为 0、固定占用 4 页、队列等待 1 条后，客户端关闭长流。 | 三轮均观察到该等待请求完成 5 token，服务累计取消 1，活跃请求归零，健康卡全部 4 页可再次分配。超过单卡上下文预算的独立请求三轮均返回 HTTP 400。这里耗尽的是配置的 KV 页池。 |
| 网关进程被杀 | 客户端完整解析第三个 SSE token 之后，探针终止网关，在原端口和同一 SQLite 日志上启动新网关，重载模型。用原请求 ID 对账，按游标 3 重放，然后同时发两条新请求。 | 已收的 3 个事件在三轮均可按编号逐字段读回（共 9/9）；游标 3 之后每轮均只有第 4 个、内容为 gateway restarted 的错误终态。新请求 6/6 完成，每轮两张卡各完成一条。 |

每轮共 8 条被接受请求，SQLite 最终状态均为 5 条完成、2 条错误、1 条取消。额外那条 HTTP 400 在接纳前返回。校验器从持久日志独立读出每条事件，与客户端记录的编号、token ID、文本、终态和响应头中的请求 ID 对账。[核验程序](../../checks/check_fault_study.py) · [第一轮客户端](gpu/data/round-1/observations.json) · [第一轮 SQLite](gpu/data/round-1/events.sqlite) · [第二轮客户端](gpu/data/round-2/observations.json) · [第三轮客户端](gpu/data/round-3/observations.json)

| GPU 轮次 | worker 故障指令到客户端错误（ms） | 新网关启动到健康（s） | 杀网关到再次健康（s） | 故障检查窗口内 GPU 采样数 |
|---|---:|---:|---:|---:|
| 1 | 90.80 | 16.57 | 16.68 | 17 |
| 2 | 89.34 | 16.92 | 17.04 | 17 |
| 3 | 97.14 | 17.21 | 17.33 | 18 |

网关再次健康的计时包含进程启动、从本地磁盘加载两个 Qwen3-4B 副本并由客户端读到健康指标。探针主动发起重启。每轮保存故障和恢复时刻、工作进程 PID、服务检查点及客户端事件。三轮同配置给出上述观察范围。

## 可恢复的内容

- 副本检测到批次派发或接收失败后，被从路由候选中剔除。该副本上其他在途或排队的流也收到错误终态。此次双卡实验对正在输出的故障流进行了逐条核查。空闲副本退出后，检测可能延迟到下一次派发，该次请求可能先收到 HTTP 200 再收到 SSE error。重新启动网关时重新建立路由及 worker。
- `--journal PATH` 开启时，每个 SSE 事件先以 SQLite FULL 同步提交，再写入连接。客户端的游标表示它已处理的最大连续序号，服务端保存可重读的事件。新网关对上一个网关的未完成请求追加一次中断终态；恢复涵盖已保存事件，继续生成未完成的回答需要新请求。重启时也未恢复上一代 KV 显存内容。该实验使用单网关独占日志、同机磁盘；默认服务关闭逐 token 记录。持久日志的吞吐成本需要独立测量。[事件日志实现](../../engine/event_journal.py) · [服务命令和重放接口](../../docs/serving.md)
- 独立的 CPU 实验也跑了三轮，使用真实服务调度器、SQLite、HTTP/SSE、两个单独进程中的可控 token 生成器，采用同样的 8 条请求与断言。综合回归在无可见 GPU 的环境中运行 16 项通过，涵盖公开 HTTP 入口的四组调度/缓存开关（同前缀从 0 到 256 token 命中）、幂等终态、独占日志、共享页引用及在途取消。[CPU 原始数据](cpu/environment.json) · [回归日志](integrated-regression.log)

## 设备、监控和复跑

GPU 正式目录 `/data/optics/JD/SN/fault-v2-final-fu3LGhkB/gpu`，CPU 目录 `/data/optics/JD/SN/fault-v2-resume-7DWLQwZN/cpu`。Qulab，nano-vLLM `bb823b3e06983d71485a8e1f23715ebd87d98ef8`，Python 3.11.16，PyTorch 2.11.0+cu128，驱动 595.99.02，aiohttp 3.13.5。每个副本的 KV 预留 144 MiB。故障夹具使用与服务相同的 Service、HTTP 应用和生产模型 worker，按轮询分卡以便指定故障对象。主入口默认使用工作量路由，正常 HTTP 路径与两种调度和缓存开关另经回归验证。[实际程序参数和源码 SHA-256](gpu/data/environment.json) · [设备与 worker 记录](gpu/data/round-1/ready-1.json)

正式运行前连续 15 个双卡采样均为零利用率且无可见计算进程；全程 127 个采样，最大相邻间隔 1.22 秒，GPU 0/1 上可见计算进程均属于实验组，重启前后每个模型 worker 均在相应 GPU 的采样中出现。采样间隙的短时工作仍可能遗漏。这是故障处理实验，没有使用稳态性能预热，也不把 3 轮取作尾延迟 SLO。[GPU 原始监控](gpu/gpu.jsonl) · [执行日志](gpu/run.log)

两次先前的双卡运行均按用户暂停指示结束，均未完成第一轮；归档保留当时已有的日志和数据库文件，未计入任何正式统计。[中断现场一](paused-01.tar.gz) · [中断现场二](paused-02.tar.gz)

在仓库根目录可直接离线复核，Python 标准库足够。18 份冻结的原始记录和回归日志与远端 SHA-256 逐项一致。[GPU 审计结果](gpu-audit.json) · [CPU 审计结果](cpu-audit.json) · [服务器校验和](remote-sha256.txt)

```sh
python -B -m checks.check_fault_study results/fault-v2/gpu/data --monitor results/fault-v2/gpu
python -B -m checks.check_fault_study results/fault-v2/cpu
```

Linux 真实复跑需准备[仓库服务环境](../../docs/serving.md)，将固定版本 nano-vLLM 加入 `PYTHONPATH`。以下示例从仓库根目录开始，输出写入全新目录。GPU 门禁按物理 0/1 监控，用设备 UUID 固定 CUDA 的可见顺序。重跑前替换模型和上游仓库路径。归档监控器以脚本方式启动探针，因此 FAULT_SOURCE 指向当前运行探针所在的 experiments 目录。

```bash
export KV_REPO="$PWD"
export FAULT_SOURCE="$KV_REPO/experiments"
export MODEL=/data/optics/JD/SN/models/Qwen3-4B
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$KV_REPO:/path/to/pinned/nano-vllm${PYTHONPATH:+:$PYTHONPATH}"
python -Bs -m unittest -v tests.test_fault_service tests.test_event_journal tests.test_stream tests.test_cache_policy tests.test_chunked_prefill
CUDA_VISIBLE_DEVICES='' python -Bs -m experiments.fault_probe --rounds 3 --out "$(mktemp -d)/cpu"
run_dir=$(mktemp -d)
cd "$run_dir"
export REPLAY_GPUS=0,1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader),$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)"
python -Bs "$KV_REPO/results/fault-v2/pair_monitor.py" "$KV_REPO/results/fault-v2/gpu_entry.py"
python -B -m checks.check_fault_study data --monitor .
```
