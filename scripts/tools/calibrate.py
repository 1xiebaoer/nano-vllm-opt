import os, sys, torch

from sympy.physics.units import temperature

sys.path.insert(0, os.path.expanduser("~/nano-vllm/my-vllm"))
from nanovllm import LLM, SamplingParams

NAMES = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
PROMPTS = [
    # ── docqa（文档问答 / 中文）─────────────────────────────
    "请用中文回答，不需要任何其他信息。第七条：出差住宿标准是什么？",
    "请用中文回答，不需要任何其他信息。第十二条：年假如何计算？",
    "请用中文回答，不需要任何其他信息。第三条：报销流程需要哪些材料？",
    "根据以下规定，员工出差期间的交通补贴标准是多少？请简要回答。",
    "合同中约定的违约金比例上限是多少？请直接给出数字。",
    "该产品的保修期限是多久？请用一句话回答。",
    "请问这份报告里提到的第三季度营收是多少？",
    "请从上述条款中找出关于保密义务的规定，并简要概括。",

    # ── translate（中英互译）────────────────────────────────
    "Translate to English: 调度器优先处理解码请求，预填请求按 token 预算分片执行。",
    "Translate to English: 该模型在单流场景下吞吐提升了两倍，但高并发时收益递减。",
    "Translate to English: 注意力机制允许模型在处理每个位置时关注序列中的所有位置。",
    "Translate to English: 我们通过量化把权重从 8GB 压缩到 4.8GB，同时保持输出一致。",
    "把下面这句话翻译成英文：分块策略决定了每个线程块处理多大的输出子矩阵。",
    "把下面这句话翻译成英文：流水线深度不足会导致内存延迟无法被计算掩盖。",
    "Translate into Chinese: The scheduler prioritizes decoding requests over prefilling ones.",
    "Translate into Chinese: Tensor cores deliver twice the throughput for int8 compared to fp16.",

    # ── summary（摘要 / 新闻稿）──────────────────────────────
    "用一句话总结：昨日，公司发布了新一代推理芯片，单卡吞吐较上代提升百分之四十。",
    "写一句话新闻稿：今日，研究团队公布了开源大模型的最新评测结果。",
    "请用不超过 30 字概括以下内容：长上下文场景下，KV Cache 的显存占用成为主要瓶颈。",
    "请把这段话压缩成一句摘要：量化技术通过降低权重精度来减少显存占用和访存带宽。",
    "用一句话概括这篇文章的核心观点：推理性能优化需要同时关注计算和访存两侧。",
    "请总结上述讨论的三个主要结论，每条不超过十个字。",
    "为一篇关于 GPU 架构演进的文章写一句导语。",
    "请用一句话描述这份报告的主要发现。",

    # ── chat（开放式对话 / 解释）─────────────────────────────
    "解释一下 Transformer 中的注意力机制，尽量简洁。",
    "什么是 KV Cache？为什么它能加速自回归生成？",
    "请解释 int8 量化和 fp16 推理的主要区别。",
    "为什么大模型推理在单流场景下是带宽瓶颈而不是算力瓶颈？",
    "请说明 PagedAttention 相比传统 KV Cache 管理的优势。",
    "什么是投机解码？它为什么能在不改变输出的前提下提速？",
    "请解释 RoPE 位置编码的基本原理。",
    "为什么需要 chunked prefill？它解决了什么问题？",
]

def main():
    llm = LLM("/data/Qwen3-4B/", max_model_len=4096)
    model=llm.model_runner.model
    stats,hooks={},[]
    for name,mod in model.named_modules():
        if not name.endswith(NAMES):
            continue
        def hook(m,inp,out,name=name):
            x=inp[0].detach()
            a=x.reshape(-1,x.shape[-1]).float().abs().amax(0)
            stats[name]=a if name not in stats else torch.maximum(stats[name],a)
        hooks.append(mod.register_forward_hook(hook))

    sp = SamplingParams(temperature=1e-6, max_tokens=32, ignore_eos=True)
    for i, p in enumerate(PROMPTS):
        llm.generate([p], sp, use_tqdm=False)
        if (i + 1) % 8 == 0:
            print(f"  {i + 1}/{len(PROMPTS)}")

    for h in hooks:
        h.remove()

    torch.save(stats, "calib_stats.pt")
    print(f"\n共 {len(stats)} 层")
    for k, v in sorted(stats.items()):
        print(f"  {k:50s} K={v.numel():5d}  amax={float(v.max()):8.2f}  mean={float(v.mean()):7.3f}")

    # 离群程度体检：max/median 比值，>50 说明通道离群明显、平滑有收益
    print("\n离群程度（max/median，越大越需要平滑）：")
    for k in list(stats)[:4]:
        v = stats[k].float()
        print(f"  {k:50s} {float(v.max() / v.median().clamp_min(1e-6)):8.1f}x")


if __name__ == "__main__":
    main()