# nano-vllm 推理引擎优化记录

环境：RTX 4090（24GB）/ Qwen3-4B（bf16，36 层）/ PyTorch + FlashAttention 2
代码：`my-vllm`（优化版）对比 `vllm-ref`（原版）

---

## 第一章 调度器：Decode 优先 + Chunked Prefill

### 1.1 原版的问题

原版 `Scheduler.schedule()` 是 **Step 级互斥**：只要 `waiting` 非空就整步走 prefill，
已经在解码的请求全部停摆。一个长 prompt 进来，所有在线请求都要等它 prefill 完。

### 1.2 改动

| 改动 | 位置 | 说明 |
|---|---|---|
| Decode 严格优先 | `scheduler.schedule()` | 先扫 `running` 排 decode，再用剩余预算排 prefill |
| Token Budget 驱动分片 | 同上 | `max_num_batched_tokens` 决定单步总预算 |
| 单步 prefill 上限 | `max_prefill_chunk=1024` | 否则长 prompt 一步吃光预算，最慢一步仍然很长 |
| 切片请求轮转 | 同上 | 排不完的请求 append 回队尾，否则它会霸占队头 12 步 |
| 重复调度 bug | 同上 | `running.popleft()` 后又被 append 回去，导致同一请求一步被调度 85 次 |

### 1.3 实验设置

```
256 条请求：255 条 × 10 token + 1 条 × 12000 token
每条生成 100 token，temperature=0.6，ignore_eos=True
前 20 个调度步让短请求进入稳定 decode，第 20 步注入长请求
max_model_len=16384，gpu_memory_utilization=0.85，各跑 3 次取中位数
```

### 1.4 结果

| 指标 | vllm-ref | my-vllm | 变化 |
|---|---|---|---|
| 端到端吞吐 | 5682 tok/s | 5406 tok/s | **−4.9%** |
| 总时长 | 4.51 s | 4.74 s | +5.1% |
| **在线请求最大 token 间隔** | **901 ms** | **138 ms** | **−84.7%** |
| 注入后纯 prefill 步 | 1 | 0 | — |
| 注入后混合步 | 0 | 12 | — |

### 1.5 分析

**吞吐为什么是负的**：prefill 从 1 次 12000 token 的大 GEMM 变成 12 次 1024 token 的小 GEMM。
每多切一步就多付一份固定开销（Python 组 batch + ~700 次 kernel launch），实测约 **20 ms/步**，
12 步 ≈ 240 ms，正好对应 −4.9%。

**为什么不用 P999**：本实验约 130 步，`P999 = sorted[int(n×0.999)]` 取到的是倒数第二个值。
ref 只有 1 个慢步，P999 抓不到（算出 27 ms）；mine 有 12 个，P999 抓得到（算出 138 ms）——
**方向会反过来**。所以一律用 **MAX（最慢一步）**。

### 1.6 结论

> 以 **4.9% 的端到端吞吐**为代价，把在线请求的最大 token 间隔从 **901 ms 降到 138 ms（−84.7%）**。

---

## 第二章 投机解码：N-gram Draft

### 2.1 可行性评估

用真实生成轨迹离线评估（`tools/ngram_probe.py`），统计每步猜 k 个草稿能接受几个：

| 负载 | 最好组合 | 平均接受 | 预期加速 |
|---|---|---|---|
| 翻译 | n=3,k=2 | 2.00 | 1.63x |
| 摘要 | n=3,k=2 | 1.84 | 1.68x |
| 文档问答 | n=4,k=2 | 1.78 | 1.12x |
| 代码 | n=3,k=2 | 1.00 | 1.08x |
| 闲聊 | — | 0.15 | 1.00x |

**盈亏平衡条件**：α = 多算一个 token 的相对耗时；需要 `平均接受长度 > k·α`。
结论：负载必须「会抄输入」才有收益。

### 2.2 实现

| 模块 | 内容 |
|---|---|
| `engine/ngram_drafter.py` | 增量 n-gram 索引（纯 CPU）：`reset/add/propose/drop`，只取满足 `p+n+k ≤ L` 的历史位置（不读未来 + 草稿永远满长度） |
| `engine/spec_sampler.py` | 贪心验证（草稿 == argmax 即接受）+ 温度采样下的无偏验证（接受概率 p(draft)，拒绝时残差重采样） |
| `engine/block_manager.py` | `can_append/may_append(seq, n)` 支持一次 k+1 个 token、可跨 block |
| `engine/model_runner.py` | `prepare_decode` 写 k+1 个槽位 + padding 对齐；**按 bs 分桶的专用 CUDA Graph** |
| `layers/attention.py` | decode 分支支持 `seqlen_q > 1`（原来写死 `q.unsqueeze(1)`） |
| `engine/scheduler.py` | 四层准入闸门、接受长度回填、drafter 懒加载 |

### 2.3 最关键的工程发现：eager 比 graph 贵 4 倍

第一版投机路径用 eager 前向，结果：

```
graph 前向（q_len=1）：  ~9 ms
eager 前向（q_len=1）： 41.9 ms
eager 前向（q_len=3）： 39.8 ms   ← q_len 不花钱，eager 才花钱
```

**结论：投机能否盈利取决于能否给 `q_len=k+1` 也抓一张 CUDA Graph。**
抓完之后 docqa 从 0.87s 降到 0.36s。

profiler 交叉验证（bs=1，20 步）：

```
kernel 时间合计：eager 215.4 ms vs graph 217.9 ms   ← 几乎相同
wall clock     ：eager 19.4 ms/步 vs graph 10.4 ms/步
CPU（cuLaunchKernel 等）：5.05 ms/步
```

**CUDA Graph 不加速 kernel，它消除的是每步 5ms 的主机侧提交开销。**

### 2.4 正确性

贪心解码（`T=1e-6`）+ 确定性 argmax（避免 bf16 平局被 Gumbel 噪声随机打破）：

| 配置 | 结果 |
|---|---|
| spec=off | 4/4 逐 token 一致 |
| spec=on（闸门全关） | 4/4 逐 token 一致 |
| spec=on（ACC_MIN=0.5，三层闸门全开） | 4/4 逐 token 一致 |
| spec=on vs off（4 并发、混合 batch） | 4/4 逐 token 一致（覆盖 padding 路径） |

### 2.5 单流收益（T=0.6，128 token）

> 基线为 86 tok/s（机器状态漂移），**只比较同批次相对值**。

| 类别 | 基线 | 投机 | 加速 |
|---|---|---|---|
| **docqa**（引用条款） | 86.0 | **174.3** | **2.03x** |
| summary（摘要） | 86.0 | 120.9 | 1.41x |
| translate（翻译） | 85.9 | 85.9 | 1.00x（闸门自动关闭） |
| chat（闲聊） | 86.0 | 86.0 | 1.00x |

### 2.6 bs 扫描（贪心，可复现）

| bs | 加速 | bs | 加速 |
|---|---|---|---|
| 1 | 2.21x | 16 | 2.04x |
| 2 | 2.28x | 32 | 1.75x |
| 4 | 2.24x | 64 | 1.37x |
| 8 | 2.16x | **128** | **0.98x** ← 交叉点 |

三层闸门开启后，bs≤8 仍保持 **1.90~2.06x**。

### 2.7 256 并发回归

| 指标 | off | on | 变化 |
|---|---|---|---|
| 吞吐 | 5103.3 tok/s | 5064.5 tok/s | **−0.76%** |
| MAX 步延迟 | 110.0 ms | 115.3 ms | +4.8% |
| 早批最大 token 间隔 | 110 ms | 115 ms | +4.5% |

### 2.8 四层准入闸门

| 层 | 条件 | 默认值 | 作用 |
|---|---|---|---|
| 结构门 | `not waiting` | — | 有 prefill 排队时不投机，避免混合 batch 串号 |
| 并发门 | `len(running) <= max(SPEC_BS 桶)` | 32 | 高并发下 padding 变成真花时间 |
| 预算门 | `len(running)*(k+1) <= CTX_BUDGET` | 20000 | roofline 饱和点（当前偏松，留作实验开关） |
| 质量门 | `spec_acc_ema >= ACC_MIN` | 0.5 | 闲聊/翻译类自动关闭；关闭后每 20 步强制重试，防止 EMA 自锁 |

**批内命中率过滤的 A/B 实测**（n=8 纯 docqa）：

| `SPEC_MIN_HIT` | tok/s |
|---|---|
| 0（关闭） | **882.4** |
| 0.4 | 843.3 |
| 0.667 | 804.7 |

过滤在混合负载上只赚 2%，在 n=8 上亏 9% → **默认关闭**，代码保留为实验开关。
原因：bs≤16 时 padding 行几乎免费（一步 24 行的计算量仅 1.2 ms，而读权重需 8.7 ms）。

### 2.9 踩过的坑

1. **草案可以「借」未来**：只要求 `p < L-n` 会读到还没生成的 token，命中率虚高；必须 `p+n+k ≤ L`
2. **一热分布的平局**：bf16 下两个候选 logits 可能完全相等，Gumbel 噪声随机打破 → 正确性测试须用确定性 argmax
3. **spec 与 prefill 同步**：`running` 只剩 1 条但 `waiting` 非空时 token 会串号（decode 行漏进 `prepare_prefill`）→ 加 `not waiting`
4. **懒加载断链**：只在「起草成功」的步同步索引，会导致一次未命中后索引永久落后一个 token → 改为「处于投机模式就每步同步」
5. **EMA 自锁**：关闭投机后不再有 draft → EMA 不更新 → 永久关闭 → 加周期性重试

---

## 第三章 性能归因与 Roofline 定位

### 3.1 op 级归因（bs=1，eager，20 步）

| 类别 | 时间 | 占比 |
|---|---|---|
| GEMM（gemvx） | 9.95 ms/步 | **92.3%** |
| triton（compile：norm/rope/采样） | 0.445 ms/步 | 4.1% |
| attention（flash splitkv + combine） | 0.33 ms/步 | 3.0% |
| store_kv_cache | 0.044 ms/步 | 0.4% |

- GEMM 带宽利用率 = 8.78 GB / 9.95 ms = **882 GB/s（峰值的 87.5%）**
- elementwise 共 **259 个 kernel/步、平均 1.72 µs**，接近 kernel 启动地板（1.22 µs）
  → 融合收益来自「减少 kernel 数量」，**不是带宽**，fp16 下天花板约 2%

### 3.2 Roofline 定位

RTX 4090：FP16 稠密 ~165 TFLOPS / 1008 GB/s ⇒ 机器平衡点 ≈ 82~164 FLOP/byte。
4B 模型每 token 需 `2×4e9 = 8 GFLOP`，权重 8 GB。

| 并发 | 算术强度 | 实测 tok/s | 算力占用 | 瓶颈 | 适合的优化 |
|---|---|---|---|---|---|
| bs=1 | 1 | 97.9 | **0.5%** | 带宽 | **投机 / 量化** |
| bs=8 | 8 | 92.1/流 | 3.6% | 带宽 | 投机 / 量化 |
| bs=32 | 32 | 82.2/流 | 12.8% | 带宽偏多 | 投机（递减） |
| bs=256 | 256 | 34.3/流 | 42% | **算力** | 投机无效；调度换延迟 |

**投机拿「闲置算力」换「串行步数」，调度拿「吞吐」换「尾延迟」，量化拿「字节数」换「带宽」——三者正交。**

### 3.3 由此得到的结论

decode 已贴近硬件下限（87.5% 带宽），同精度 GEMM 最多再抠 12.5%，实际只有 3~8%。
**唯一能突破的是「少读字节」——即权重量化。**

---

## 第四章 W8A16 权重量化

### 4.1 实现

| 部分 | 做法 |
|---|---|
| 量化方式 | per-output-channel 对称量化（RTN），`scale = amax/127`，权重存 int8 |
| kernel | Triton 反量化融合 GEMM：加载 int8 → 寄存器内 `to(fp16)*scale` → `tl.dot` 累加，**权重不落地为 fp16** |
| M 分派 | `M≤16` 用 `BLOCK_M=16`（pad，使 decode 与投机同价）；大 M 用 `BLOCK_M=64` |
| 模块替换 | 先按原逻辑加载 fp16 模型，再遍历 `nn.Linear` 原地量化替换为 `QuantLinear(int8, scale)`，释放 fp16 |
| lm_head | `tie_word_embeddings=True` 使 lm_head 与 embed 共享权重 → lm_head 单独保留一份 int8，embedding 保持 fp16 |

### 4.2 结果

| 指标 | fp16 | W8 | 变化 |
|---|---|---|---|
| 权重 | 8.12 GB | **4.82 GB** | **−41%** |
| 峰值显存 | 21.09 GB | **19.77 GB** | −6.3% |
| 同卡 KV 容量 | 87040 tok | **100608 tok** | **+15.6%** |
| 单流吞吐 | 95.5 | **136.0** | **1.42x** |
| 单流 + 投机 | 95.5 | **219.7** | **2.30x** |
| 单流 + 投机（贪心） | 93.6 | **254.5** | **2.72x** |
| 256 并发 | 5100 | 4560 | **−10.6%** |
| KV 临界并发 | 2656 | 2479 | −6.7% |
| 正确性（W8 下 spec off/on） | — | 64/64 一致 | ✅ |

### 4.3 一个被实测推翻的预测

**原本的预测**：显存降 6.3%、KV 容量 +15.6%，256 并发下抢占会大幅减少，从而「容量反超算力」、整体转正。

**实测**：

| | preempt | wasted | 吞吐 | 耗时 |
|---|---|---|---|---|
| fp16 | 86 | 3166 | **2656** | 9.64 s |
| W8 | **60（−30%）** | **2533（−20%）** | 2479 | 10.33 s |

抢占确实少了 26 次、少浪费 633 个 token，但**每步 13% 的计算损失更大**：

```
抢救回的浪费：633 token × ~0.1 ms/token ≈ 63 ms   （占 9.64 s 的 0.65%）
每步多花的钱：13% × 9.64 s ≈ 1.25 s
净亏 ≈ 1.2 s   ✅ 与实测的 +0.69 s 同量级（抢占本身也有随机性）
```

**预测错在哪**：按 `n × (prompt+gen)` 估需求时**忽略了 block 是 256 token 粒度**——

```
每条约 380 token → 实际占 2 个 block = 512 token
256 条 × 2 = 512 个 block
fp16 只有 340，W8 只有 393 → 两边都不够
```

所以不是「W8 刚好装下」，而是「两边都在抢，W8 抢得轻一点」。
**要让 W8 反超，需求必须落在 340~393 之间——但那种负载下并发低、M 小，又回到了 W8 本来就赢的区间。**

### 4.4 根因：反量化开销随 M/BLOCK_M 放大

kernel 按 `BLOCK_M` 切分行，每个 M-block 都要**重新加载并反量化整份权重**：

```
M=1   , BM=16 → 1 次权重读取
M=256 , BM=64 → 4 次权重读取（4 × 4.8 GB ≈ 19 GB）
```

fp16 的 cuBLAS 有更深的 L2 复用与更大的 M 分块，所以大 M 下反而更快。
**要全场景收益，需要 Marlin 级的 split-K / 权重预取 kernel**，而不是朴素的按行分块。

### 4.5 结论

> W8A16 的适用区间是 **「低并发 + 长上下文」**：单流 1.42x（带宽赢），叠加投机 2.30x（贪心 2.72x）；
> 256 并发下因算力饱和降为 0.89x。

| 场景 | M | KV 压力 | W8 |
|---|---|---|---|
| 单流短对话 | 1 | 低 | **1.42x** ✅ |
| 单流长上下文 | 1 | 高 | **更快** ✅ 带宽 + 容量双赢 |
| 256 并发短请求 | 256 | 中 | 0.89x ❌ 算力输 |
| 256 并发 + 容量临界 | 256 | 高 | 0.93x ❌ 容量救不回算力 |

**这与投机解码完全同构——两者的收益都由 M 决定：**

```
投机：M 小 → 多算 k 个 token 免费      → 赚
量化：M 小 → 多算的反量化 ALU 也免费  → 赚
M 大 → 两者都亏
```

---

## 第五章 已知限制

| 限制 | 说明 |
|---|---|
| 投机 bs > 32 不启用 | bs=128 时加速比 0.98x，已无收益 |
| EMA 是全局单值 | 负载切换后需重新爬升，退场阶段的加速机会会丢失 |
| 无迟滞 | EMA 卡在阈值附近时可能反复开关（已有 20 步重试兜底） |
| 阈值来自单负载标定 | `CTX_BUDGET`、`ACC_MIN` 在 Qwen3-4B 上标定，换模型需重测 |
| W8 大 M 下退化 | 反量化 + 权重重读按 `M/BLOCK_M` 放大，256 并发 −10.6%；根治需 Marlin 级 kernel |
| W8 缺 PPL 评估 | 目前只验证了 kernel 正确性与逐 token 一致性，没有 PPL 退化数据 |

---

## 第六章 配置表

| 环境变量 | 默认值 | 作用 |
|---|---|---|
| `NANOVLLM_SPEC` | 0 | 投机总开关 |
| `NANOVLLM_SPEC_K` | 2 | 草稿个数 k |
| `NANOVLLM_SPEC_BS` | 1,2,4,8,16,32 | 抓图桶；**并发闸门 = max(桶)** |
| `NANOVLLM_SPEC_CTX_BUDGET` | 20000 | 上下文/算力闸门 |
| `NANOVLLM_SPEC_ACC_MIN` | 0.5 | 接受率闸门（EMA 下限） |
| `NANOVLLM_SPEC_ALPHA` | 0.25 | EMA 平滑系数 |
| `NANOVLLM_SPEC_MIN_HIT` | 0 | 批内命中率过滤（A/B 后默认关闭） |
| `NANOVLLM_W8` | 0 | W8A16 权重量化开关 |

> `NANOVLLM_SPEC_MAX_BS` **已废弃**：并发闸门直接由 `SPEC_BS` 的桶最大值推导，
> 避免两个变量不一致时 bucket 找不到、静默回退到 eager（慢 4 倍且不报错）。

---

## 第七章 简历 bullet

**调度器**

> 重构 Scheduler 为 Decode 严格优先 + Token Budget 驱动的 Chunked Prefill（chunk=1024，切片请求轮转回队尾）。Qwen3-4B / 256 并发 / 12k token 长请求中途插入时，在线请求**最大 token 间隔从 901ms 降至 138ms（−84.7%）**，代价是端到端吞吐 −4.9%。

**投机解码**

> 实现 training-free 的 N-gram 投机解码（n=3, k=2）：增量索引起草器、贪心/无偏双模式验证、KV 槽位回滚，以及**按 batch 尺寸独立捕获的 CUDA Graph**（消除 eager 前向 4 倍开销）。通过标定 bs=1~128 的收益曲线确定拐点，并设计**四层自适应闸门**（混合批 / 并发上限 / 上下文体量 / 接受率 EMA）。结果：单流引用型负载 **2.03x**，bs≤8 保持 **1.9~2.1x**；256 并发下自适应关闭投机，开销仅 **−0.76%**。

**权重量化**

> 实现 W8A16 权重量化（per-output-channel RTN）与 Triton 反量化融合 GEMM，`M≤16` 统一 pad 使 decode 与投机同价。权重 **8.12 → 4.82 GB（−41%）**、峰值显存 **−6.3%**、同卡 KV 容量 **+15.6%**；单流吞吐 **1.42x**，叠加投机达 **2.30x**（贪心 2.72x）。实测 256 并发下因反量化开销随 `M/BLOCK_M` 放大降为 **0.89x**，据此定位为**低并发优化**，并给出根治方向（Marlin 级 split-K kernel）。

**性能分析**

> 用 profiler 做三层归因（step / op / roofline）：decode 的 GEMM 占 **92.3%**、带宽利用率 **87.5%**，已贴近硬件下限；通过 eager 与 CUDA Graph 对照（kernel 时间 215 vs 218ms、wall clock 19.4 vs 10.4ms/步）量化出 CUDA Graph 消除的是主机侧提交开销而非 kernel 时间。

**引擎修复**

> 定位并修复调度器「decode 请求被重复入队」缺陷（同一请求单步被调度 85 次，输出退化为复读），以及与 prefill 混批时的 token 串号问题；通过与 HuggingFace 逐 token 对齐验证修复后推理结果完全一致。

---

## 附录：实验脚本

| 脚本 | 用途 |
|---|---|
| `tools/dump_trace.py` + `tools/ngram_probe.py` | 离线评估投机可行性 |
| `bench_final.py` | 调度器：吞吐 / 步延迟 / 最大间隔 / TTFT / 显存 |
| `bench_spec.py` | 投机：单流吞吐 |
| `bench_spec_multi.py` | 投机：1~128 并发吞吐 + 逐 token 正确性比对（`--greedy --dump`） |
| `golden_check.py` | 正确性：与金标准逐 token 比对 |
| `profile_ops.py` | op 级归因（eager / graph / prefill 三组） |
| `tools/quantize_w8.py` | 离线 W8 量化 |
