# 两条真实工单为什么在开关前缀缓存时分叉

在主实验的第一轮，固定普通调度和每步 128 token，从缓存关闭和开启的配对结果中选出两个完整页命中但输出不同的工单。一个在读取输入后立即分叉，另一个在输出中途分叉。保持各自原始提示和分叉前两路共有的生成历史，把每条工单独立放进 B=1 的受控环境。在这两处，**整个词表的 logits 在缓存开、关之间逐元素相等；原实验选中的两个候选在独立全上下文重算侧均并列最高。** 两条单请求重放均读到了预期物理页。本实验没有保存或重建原并发批次，原批次的分叉原因仍未单独归因。

| 原工单、分叉点 | 原实验 cache 关 / 开（token ID） | 单请求重放 cache 关 / 开 | 重算选取 | 重算对原两个候选的分数 |
|---|---|---|---:|---|
| 21，第 9 个输出 | 104120 / 70589 | 104120 / 104120 | 70589 | 17.625 / 17.625 |
| 48，第 1 个输出 | 77557 / 220 | 220 / 220 | 220 | 17.625 / 17.625 |

工单 21 原提示有 710 个 token。送入两路已有的 8 个生成 token 后，两条隔离路径都使用单行 decode，查询长 1，上下文长 718。两路都给候选 104120、70589 打出 17.750 和 17.625。工单 48 的提示有 716 个 token，首 token 的最后一个 prefill 块在两路都使用 76 个查询 token，键上下文长 716，两路都给两候选 17.625。对全词表，隔离路径相对完整重算的最大绝对差分别是 0.21875 和 0.1875；开、关两路在目标位置彼此的最大绝对差均为 0。数值来自 Qwen3-4B BF16 前向；记录的是模型输出分数，未经过 softmax。

## 选例与页表核验

按主实验 trace 顺序，分别选首个“首 token 不同”和首个“后续 token 不同”、cache 开启时首次复用恰好一页、能找到更早同前缀工单的样本。用真实工单 2 给工单 21 预热、真实工单 3 给工单 48 预热。两种开关都先跑了一份不同前缀的真实工单 0，使物理页 0 对应干扰前缀。同前缀的起始页实际是物理页 2。原实验两工单首次接纳用的是原进程的页 4 和页 7；物理页号只在各自的页池内有效。

每次隔离运行新建相同的 16 页调度器，用固定上游 `prepare_prefill` / `prepare_decode` 产生的 GPU 输入与页表执行真实模型。缓存关时查询与键跨度之差为 0；缓存开时首次执行跨度差为 256，GPU 页表实际给出页 2。完成后读取 GPU 上该物理页所有层的 KV，开缓存目标页和预热来源页 SHA-256 完全一致。关闭缓存的目标首块在另一物理页 5。每个待输出位置另外用专用页 16–19 从头重算同一真实上下文，再沿两条原输出的共同历史推进。缓存开关必然改变前期处理的总 token 数与步数，各个**产生输出**的目标步则已核对批大小、查询长度、上下文长度一致。[原始输入、候选分数、物理页与逐步形状](records.jsonl)

## 复验

物理 GPU 1，RTX 4090，驱动 595.99.02。沿用主实验固定版本的 nano-vLLM 与 Qwen3-4B 权重。空闲基线连续 15 个采样均为零利用率且无计算进程，全部 33 个采样中未见目标卡组外计算进程，最大采样间隔 1.151 秒。该诊断收集 logits 与页内容，不用于比较延迟。[监控命令与设备标识](monitor-result.json) · [设备采样](gpu.jsonl) · [文件 SHA-256](remote-sha256.txt) · [主实验源文件与环境](../reproduction.json)

实测目录为 `/data/optics/JD/SN/cache-v2-identity-YvTzmmAF`，[监控记录](monitor-result.json)保留当时的完整命令。本诊断的 `probe.py` 导入与实测同时封存的平铺源码。复跑时从当前仓库根目录开始，将[实测源码包](../measured-sources.zip)解压到新目录，准备本地 Qwen3-4B 权重及固定版本 nano-vLLM。归档核验程序按物理设备编号 1 检查该诊断，以下命令需在这张卡已分配且空闲时执行。

```sh
KV_REPO="$PWD"
RUN="$(mktemp -d)"
export MODEL=/path/to/Qwen3-4B
export NANO_REPO=/path/to/pinned/nano-vllm
python -m zipfile -e "$KV_REPO/results/cache-v2/measured-sources.zip" "$RUN/source"
export PYTHONPATH="$RUN/source:$NANO_REPO${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
cd "$RUN"
python -Bs source/gpu_watch.py --device 1 -- python -Bs "$KV_REPO/results/cache-v2/diagnostic/probe.py" \
  --model "$MODEL" --dataset "$KV_REPO/results/cache-v2/data" --output records.jsonl
python -B "$KV_REPO/results/cache-v2/diagnostic/check.py" . --source-data "$KV_REPO/results/cache-v2/data"
```

原测量窗口已在 Qulab 对主实验首轮逐条核对。在当前仓库根目录运行 `python -B results/cache-v2/diagnostic/check.py results/cache-v2/diagnostic --source-data results/cache-v2/data` 可离线完成相同的原始记录对账。[诊断入口](probe.py) · [独立核验](check.py)
