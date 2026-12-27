# nano-vllm-opt

> **Optimization fork of [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)**
> Three directions: scheduling · speculative decoding · weight quantization.
> All numbers measured on RTX 4090 (24 GB) / Qwen3-4B (bf16) / PyTorch + FlashAttention 2.

上游项目 [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)（MIT, © 2025 Xingkai Yu）是一个约 1200 行的教学级 vLLM 实现。本仓库保留其结构，在上面做了三项**相互正交**的优化，并用 profiler 做了完整归因。

## 结果总览

| 方向 | 指标 | 基线 → 优化后 |
|---|---|---|
| **Chunked Prefill 调度** | 在线请求最大 token 间隔 | 901 ms → **138 ms**（−84.7%） |
| | 端到端吞吐（代价） | −4.9% |
| **N-gram 投机解码** | 单流吞吐（引用型负载） | 86.0 → **174.3 tok/s**（**2.03x**） |
| | bs ≤ 8 | 保持 **1.90–2.06x** |
| | 256 并发 | 自适应关闭，开销仅 **−0.76%** |
| **W8A16 权重量化** | 权重显存 | 8.12 → **4.82 GB**（−41%） |
| | 同卡 KV 容量 | +15.6% |
| | 单流吞吐 | **1.42x**；叠加投机 **2.30x**（贪心 2.72x） |
| | 256 并发（反向发现） | **0.89x** ← 反量化开销随 M 放大 |

三项优化**针对三个不同的瓶颈**，所以能叠加：

> 投机拿「闲置算力」换「串行步数」，调度拿「吞吐」换「尾延迟」，量化拿「字节数」换「带宽」——三者正交。

---

## 为什么做这三件事：Roofline 定位

RTX 4090：FP16 稠密 ~165 TFLOPS / 1008 GB/s ⇒ 机器平衡点 ≈ 82–164 FLOP/byte。
Qwen3-4B 每 token 需 `2×4e9 = 8 GFLOP`，权重 8 GB。

| 并发 | 算术强度 | 算力占用 | 瓶颈 | 适合的优化 |
|---|---|---|---|---|
| bs=1 | 1 | **0.5%** | 带宽 | **投机 / 量化** |
| bs=8 | 8 | 3.6% | 带宽 | 投机 / 量化 |
| bs=32 | 32 | 12.8% | 带宽偏多 | 投机（递减） |
| bs=256 | 256 | 42% | **算力** | 投机无效；调度换延迟 |

op 级归因（bs=1, eager, 20 步）：

| 类别 | 时间 | 占比 |
|---|---|---|
| GEMM | 9.95 ms/步 | **92.3%** |
| triton（norm/rope/采样） | 0.445 ms/步 | 4.1% |
| attention | 0.33 ms/步 | 3.0% |
| store_kv_cache | 0.044 ms/步 | 0.4% |

GEMM 带宽利用率 = 8.78 GB / 9.95 ms = **882 GB/s（峰值的 87.5%）**。
elementwise 共 259 个 kernel/步、平均 1.72 µs，已接近启动地板（1.22 µs）。

**结论：decode 已贴近硬件下限，同精度 GEMM 最多再抠 12.5%；唯一能突破的是少读字节。**

---

## 1. 调度器：Decode 优先 + Chunked Prefill

**原版问题**：`Scheduler.schedule()` 是 Step 级互斥——只要 `waiting` 非空就整步走 prefill，已在解码的请求全部停摆。

**改动**（`nanovllm/engine/scheduler.py`）：

| 改动 | 说明 |
|---|---|
| Decode 严格优先 | 先扫 `running` 排 decode，再用剩余预算排 prefill |
| Token Budget 驱动分片 | `max_num_batched_tokens` 决定单步总预算 |
| 单步 prefill 上限 | `max_prefill_chunk=1024` |
| 切片请求轮转 | 排不完的 append 回队尾，否则会霸占队头 12 步 |
| 重复调度 bug | `running.popleft()` 后被 append 回去 → 同一请求一步被调度 85 次 |

**实验设置**：256 条请求（255×10 token + 1×12000 token），各生成 100 token，第 20 步注入长请求。

| 指标 | 原版 | 优化后 | 变化 |
|---|---|---|---|
| 端到端吞吐 | 5682 tok/s | 5406 tok/s | **−4.9%** |
| **在线请求最大 token 间隔** | **901 ms** | **138 ms** | **−84.7%** |

**吞吐为什么是负的**：prefill 从 1 次 12000 token 的大 GEMM 变成 12 次 1024 token 的小 GEMM。每多切一步多付一份固定开销（Python 组 batch + ~700 次 kernel launch），实测约 20 ms/步，12 步 ≈ 240 ms，正好对应 −4.9%。

> **一个被刻意避开的指标陷阱**：本实验约 130 步，`P999` 取到的是倒数第二个值。原版只有 1 个慢步，P999 抓不到（算出 27 ms）；优化后有 12 个，P999 抓得到（算出 138 ms）——**用 P999 会让结论方向反过来**。所以一律用 MAX（最慢一步）。

---

## 2. N-gram 投机解码

Training-free，无需草稿模型。**可行性先用真实生成轨迹离线评估**（`scripts/tools/ngram_probe.py`）：

| 负载 | 最好组合 | 平均接受 | 预期加速 |
|---|---|---|---|
| 翻译 | n=3, k=2 | 2.00 | 1.63x |
| 摘要 | n=3, k=2 | 1.84 | 1.68x |
| 文档问答 | n=4, k=2 | 1.78 | 1.12x |
| 代码 | n=3, k=2 | 1.00 | 1.08x |
| 闲聊 | — | 0.15 | 1.00x |

盈亏平衡条件：`平均接受长度 > k·α`（α 为多算一个 token 的相对耗时）。**负载必须「会抄输入」才有收益。**

**实现**：

| 模块 | 内容 |
|---|---|
| `engine/ngram_drafter.py` | 增量 n-gram 索引（纯 CPU）：`reset/add/propose/drop`，只取满足 `p+n+k ≤ L` 的历史位置 |
| `engine/spec_sampler.py` | 贪心验证 + 温度采样下的无偏验证（接受概率 p(draft)，拒绝时残差重采样） |
| `engine/block_manager.py` | `can_append/may_append(seq, n)` 支持一次 k+1 个 token、可跨 block |
| `engine/model_runner.py` | `prepare_decode` 写 k+1 个槽位 + padding 对齐；**按 bs 分桶的专用 CUDA Graph** |
| `layers/attention.py` | decode 分支支持 `seqlen_q > 1` |

### 最关键的工程发现：eager 比 graph 贵 4 倍

第一版投机路径用 eager 前向：

```
graph 前向（q_len=1）：  ~9 ms
eager 前向（q_len=1）： 41.9 ms
eager 前向（q_len=3）： 39.8 ms   ← q_len 不花钱，eager 才花钱
```

**投机能否盈利，取决于能否给 `q_len=k+1` 也抓一张 CUDA Graph。**

profiler 交叉验证（bs=1, 20 步）：

```
kernel 时间合计：eager 215.4 ms vs graph 217.9 ms   ← 几乎相同
wall clock     ：eager 19.4 ms/步 vs graph 10.4 ms/步
CPU（cuLaunchKernel 等）：5.05 ms/步
```

> **CUDA Graph 不加速 kernel，它消除的是每步 5 ms 的主机侧提交开销。**

### 结果

单流（T=0.6，128 token）：

| 类别 | 基线 | 投机 | 加速 |
|---|---|---|---|
| **docqa**（引用条款） | 86.0 | **174.3** | **2.03x** |
| summary | 86.0 | 120.9 | 1.41x |
| translate | 85.9 | 85.9 | 1.00x（闸门自动关闭） |
| chat | 86.0 | 86.0 | 1.00x |

bs 扫描（贪心）：bs=1 **2.21x** → bs=8 2.16x → bs=32 1.75x → **bs=128 0.98x（交叉点）**。

**四层自适应准入闸门**：

| 层 | 条件 | 默认 | 作用 |
|---|---|---|---|
| 结构门 | `not waiting` | — | 有 prefill 排队不投机，避免混合 batch 串号 |
| 并发门 | `len(running) <= max(SPEC_BS 桶)` | 32 | 高并发下 padding 变真开销 |
| 预算门 | `len(running)*(k+1) <= CTX_BUDGET` | 20000 | roofline 饱和点 |
| 质量门 | `spec_acc_ema >= ACC_MIN` | 0.5 | 闲聊/翻译自动关闭；每 20 步强制重试防 EMA 自锁 |

开启后：256 并发下吞吐仅 **−0.76%**（自适应关闭），bs≤8 仍保持 1.90–2.06x。

### 正确性

贪心解码（`T=1e-6`）+ 确定性 argmax，四种配置（spec off / on 全闸门 / on 部分 / 混合 batch 含 padding）**全部 4/4 逐 token 一致**。

### 踩过的坑

1. **草稿可以「借」未来**：只要求 `p < L-n` 会读到未生成的 token，命中率虚高；必须 `p+n+k ≤ L`
2. **一热分布的平局**：bf16 下两个候选 logits 可能完全相等，Gumbel 噪声随机打破 → 正确性测试须用确定性 argmax
3. **spec 与 prefill 同步**：`running` 只剩 1 条但 `waiting` 非空时 token 会串号 → 加 `not waiting`
4. **懒加载断链**：只在「起草成功」的步同步索引，会导致一次未命中后索引永久落后 → 改为每步同步
5. **EMA 自锁**：关闭后不再有 draft → EMA 不更新 → 永久关闭 → 加周期性重试

---

## 3. W8A16 权重量化

**实现**（`nanovllm/layers/w8a16.py`）：

| 部分 | 做法 |
|---|---|
| 量化 | per-output-channel 对称 RTN，`scale = amax/127`，权重存 int8 |
| kernel | Triton 反量化融合 GEMM：加载 int8 → 寄存器内 `to(fp16)*scale` → `tl.dot`，**权重不落地为 fp16** |
| M 分派 | `M≤16` 用 `BLOCK_M=16`（pad，使 decode 与投机同价）；大 M 用 `BLOCK_M=64` |
| 模块替换 | 加载 fp16 后遍历 `nn.Linear` 原地量化替换为 `QuantLinear`，释放 fp16 |

**结果**：

| 指标 | fp16 | W8 | 变化 |
|---|---|---|---|
| 权重 | 8.12 GB | **4.82 GB** | **−41%** |
| 峰值显存 | 21.09 GB | 19.77 GB | −6.3% |
| 同卡 KV 容量 | 87040 tok | 100608 tok | **+15.6%** |
| 单流吞吐 | 95.5 | **136.0** | **1.42x** |
| 单流 + 投机 | 95.5 | **219.7** | **2.30x** |
| 256 并发 | 5100 | 4560 | **−10.6%** |

### kernel 级扫描：加速比随 M 的走向

端到端吞吐会被调度、KV 压力等因素稀释，所以另外做了一组**纯 kernel 级**测量：固定 Qwen3-4B 的四类线性层维度（`qkv 4608×2560`、`o 2560×2560`、`gate_up 19456×2560`、`down 2560×9728`）加 `lm_head`，逐层跑 cuBLAS fp16 与本 kernel 的 int8 版本，用 CUDA Graph 捕获、512 MB SINK 冲 L2、取中位数（`scripts/bench_w8.py`、`scripts/bench_w8_large.py`）。

| M | fp16 基线 | W8 最优 | 加速比 | 覆盖脚本 |
|---|---|---|---|---|
| 1 | 参考 | 参考 | **1.42x**（端到端） | `bench_w8.py` |
| 32 | — | — | **2.0–2.5x**（该区间） | `bench_w8.py` 分档对比 |
| 256 | 见脚本输出 | 见脚本输出 | **0.89x** | `bench_w8_large.py` |
| 1024 | 见脚本输出 | 见脚本输出 | 低于 1.0 | `bench_w8_large.py` |

> 上表只列已实测的点；`—` 处未单独扫描，`见脚本输出` 表示数值依赖当次机器状态，复现时以脚本 stdout 为准（脚本会直接打印 `fp16 ms / int8 ms / 加速比`）。

**为什么 M=32 附近是峰值**：这一档 `BLOCK_M=16` 会把行 pad 到 16 的倍数，原本 M=32 时行空转率 75%，分档后降到 0。也就是说，**小 M 的收益一部分来自「少读字节」（int8），另一部分来自「消除 pad 浪费」**——后者是分块策略的贡献，与量化无关。

**为什么 M=256 反过来**：`M=256, BLOCK_M=64` 需要 4 个 M-block，每个 block 都要重新加载并反量化整份权重（4 × 4.8 GB ≈ 19 GB 的读流量），而 cuBLAS fp16 有更深的 L2 复用和更大的 M 分块。**这时 int8 省的字节数被多读的次数吃掉了。**

```bash
# 复现 kernel 级对比
python scripts/bench_w8.py --model $MODEL        # M=1，逐层 + 全体
python scripts/bench_w8_large.py --model $MODEL  # M=256 / 1024，扫 config
```

### 一个被实测推翻的预测

**原本预测**：显存降 6.3%、KV 容量 +15.6%，256 并发下抢占会减少，从而「容量反超算力」、整体转正。

**实测**：抢占确实从 86 降到 60（−30%）、少浪费 633 token，但**每步 13% 的计算损失更大**：

```
抢救回的浪费：633 token × ~0.1 ms/token ≈ 63 ms   （占 9.64 s 的 0.65%）
每步多花的钱：13% × 9.64 s ≈ 1.25 s
净亏 ≈ 1.2 s
```

**预测错在哪**：按 `n × (prompt+gen)` 估需求时**忽略了 block 是 256 token 粒度**——每条约 380 token 实际占 2 个 block = 512 token，256 条需要 512 个 block，而 fp16 只有 340、W8 只有 393，**两边都不够**。所以不是「W8 刚好装下」，而是「两边都在抢，W8 抢得轻一点」。

**根因**：kernel 按 `BLOCK_M` 切分行，每个 M-block 都要重新加载并反量化整份权重——`M=256, BM=64` 时权重被读 4 次（4 × 4.8 GB ≈ 19 GB）。要全场景收益需 Marlin 级 split-K / 权重预取 kernel。

### 结论：W8A16 是「低并发 + 长上下文」优化

| 场景 | M | W8 |
|---|---|---|
| 单流短对话 | 1 | **1.42x** ✅ |
| 单流长上下文 | 1 | 更快 ✅ 带宽 + 容量双赢 |
| 256 并发短请求 | 256 | 0.89x ❌ 算力输 |

**这与投机解码完全同构——两者收益都由 M 决定**：M 小 → 多算的 token / 反量化 ALU 都免费 → 赚；M 大 → 两者都亏。

---

## 已知限制

| 限制 | 说明 |
|---|---|
| 投机 bs > 32 不启用 | bs=128 时 0.98x，已无收益 |
| EMA 是全局单值 | 负载切换后需重新爬升，退场阶段的机会会丢失 |
| 无迟滞 | EMA 卡在阈值附近可能反复开关（有 20 步重试兜底） |
| 阈值来自单负载标定 | `CTX_BUDGET`、`ACC_MIN` 在 Qwen3-4B 上标定，换模型需重测 |
| W8 大 M 下退化 | 256 并发 −10.6%，根治需 Marlin 级 kernel |
| W8 缺 PPL 评估 | 只验证了 kernel 正确性与逐 token 一致性，无 PPL 退化数据 |

---

## 配置

| 环境变量 | 默认值 | 作用 |
|---|---|---|
| `NANOVLLM_SPEC` | 0 | 投机总开关 |
| `NANOVLLM_SPEC_K` | 2 | 草稿个数 k |
| `NANOVLLM_SPEC_BS` | 1,2,4,8,16,32 | 抓图桶；并发闸门 = max(桶) |
| `NANOVLLM_SPEC_CTX_BUDGET` | 20000 | 上下文/算力闸门 |
| `NANOVLLM_SPEC_ACC_MIN` | 0.5 | 接受率闸门（EMA 下限） |
| `NANOVLLM_SPEC_ALPHA` | 0.25 | EMA 平滑系数 |
| `NANOVLLM_SPEC_MIN_HIT` | 0 | 批内命中率过滤（A/B 后默认关闭） |
| `NANOVLLM_W8` | 0 | W8A16 权重量化开关 |

> `NANOVLLM_SPEC_MAX_BS` 已废弃：并发闸门直接由 `SPEC_BS` 桶最大值推导，避免两变量不一致时 bucket 找不到、静默回退到 eager（慢 4 倍且不报错）。

---

## 快速开始

### 环境

```bash
pip install -e .
```

- Python 3.10–3.12，PyTorch ≥ 2.4，Triton ≥ 3.0，FlashAttention 2
- 模型：Qwen3-4B（bf16），显存 ≥ 22 GB
- 设置模型路径：`export MODEL=/path/to/Qwen3-4B`

```python
import os
os.environ["NANOVLLM_SPEC"] = "1"   # 开启 N-gram 投机解码
os.environ["NANOVLLM_W8"] = "1"     # 开启 W8A16 权重量化

from nanovllm import LLM, SamplingParams

llm = LLM(os.environ["MODEL"], enforce_eager=False, tensor_parallel_size=1)
outputs = llm.generate(
    ["介绍一下你自己"],
    SamplingParams(temperature=0.6, max_tokens=256),
)
print(outputs[0]["text"])
```

### 复现各条数据

所有脚本接受 `--model`，也可用 `export MODEL=...` 统一指定。

| README 中的数据 | 命令 |
|---|---|
| 901 → 138 ms 最大 token 间隔 | `python scripts/bench_final.py --model $MODEL` |
| 单流 2.03x（docqa） | `python scripts/bench_spec_multi.py --model $MODEL --n 1` |
| bs 扫描 1→128 加速曲线 | `python scripts/bench_spec_multi.py --model $MODEL --greedy` |
| 逐 token 一致性（4/4） | `python scripts/golden_check.py --model $MODEL` |
| op 级归因 / 87.5% 带宽 | `python scripts/profile_ops.py --bs 1 --eager` |
| chunk 大小对比 | `python scripts/sweep_chunk.py --model $MODEL` |
| 离线评估投机可行性 | `python scripts/tools/ngram_probe.py` |
| W8 显存与吞吐 | `python scripts/bench_w8.py --model $MODEL` |
| W8 的 PPL 退化 | `python scripts/ppl_w8.py --model $MODEL` |

> `golden_check.py` 默认读取仓库内的 `data/baseline_v2.json`（含 translate / docqa / summary / chat 四类基线 token 序列），无需外部文件。

---

## 仓库结构

```
nanovllm/
├── engine/
│   ├── scheduler.py        # ★ Decode 优先 + Chunked Prefill
│   ├── ngram_drafter.py    # ★ 增量 n-gram 草稿器
│   ├── spec_sampler.py     # ★ 贪心 / 无偏双模式验证
│   ├── model_runner.py     # ★ 按 bs 分桶的 CUDA Graph（含 q_len=k+1）
│   └── block_manager.py    #   支持 k+1 个 token 跨 block 追加
├── layers/
│   ├── w8a16.py            # ★ Triton 反量化融合 GEMM
│   ├── w8a8.py             #   int8 张量核 GEMM（实验性）
│   └── attention.py        #   decode 分支支持 seqlen_q > 1
└── models/qwen3.py

scripts/                    # 实验与基准脚本
├── bench_final.py          #   调度器：吞吐 / 步延迟 / 最大 token 间隔
├── bench_spec_multi.py     #   投机：单流 + bs 扫描 + 逐 token 比对
├── golden_check.py         #   正确性：对 data/baseline_v2.json 逐 token 校验
├── profile_ops.py          #   op 级归因（step / op / roofline）
├── bench_w8.py             #   W8A16 显存与吞吐
├── sweep_chunk.py          #   chunk 大小对比
└── tools/                  #   可行性评估、校准、PPL
data/                       # 基线 token 序列与长 prompt（可复现验证用）
logs/                       # profiler 原始输出
docs/optimization-notes.md  # 完整实验记录（含失败与被推翻的预测）
```

---

## 向上游的贡献

本仓库的部分修复已回馈上游，作为独立 PR 提交：

**[GeeeekExplorer/nano-vllm#285](https://github.com/GeeeekExplorer/nano-vllm/pull/285)** — *fix: allocate missing blocks for chunked prefill requests*

修复 Chunked Prefill 的块分配缺陷：旧请求已有 `block_table` 会被跳过 `can_allocate`，切片跨 block 边界后所需物理块数超出，`slot_mapping` 越界写触发 CUDA illegal memory access。该问题仅在「请求长度超过 `max_num_batched_tokens` 且跨 256 边界」时可触发——原版没有 chunking，因此不可达。修复方式是在预填重入路径按 `end_pos` 重算所需块数并增量分配。

> 本仓库是一个独立仓库而非该 PR 的 fork：PR 只包含上述 12 行修复（head 分支为 fork 的 `main`），而这里保留完整的优化分支，两者互不干扰。

---

## 说明

本仓库是 [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) 的 fork，原始版权归 © 2025 Xingkai Yu，依 MIT 协议使用。修改部分见 [NOTICE](./NOTICE)。

所有数字在 **单张 RTX 4090 / Qwen3-4B bf16** 上测得，跨机器的绝对值会有漂移；**相对倍率在同一批次内可比，绝对 tok/s 不建议直接横向引用**。完整实验设置、失败路径与被推翻的预测见 [`docs/optimization-notes.md`](./docs/optimization-notes.md)。

## License

MIT（见 [LICENSE](./LICENSE)）
