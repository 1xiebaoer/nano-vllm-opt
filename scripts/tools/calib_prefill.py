import os, sys, torch
sys.path.insert(0, os.path.expanduser("~/nano-vllm/my-vllm"))
from transformers import AutoTokenizer
from nanovllm import LLM
from nanovllm.utils.context import set_context, reset_context

MODEL = "/data/Qwen3-4B/"
NAMES = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")

# 用 TEXTS 的前几条（和 ppl_engine 同源）
TEXTS = [
    "第十五条 员工出差期间的住宿标准按照职级执行，一线城市每晚不超过六百元，"
    "二线城市不超过四百元，超出部分由个人承担。交通费凭票据实报销。",
    "The scheduler must balance two competing goals: minimizing time-to-first-token "
    "for new requests, and maximizing overall throughput for the batch. Prioritizing "
    "decoding keeps inter-token latency stable, while chunked prefill bounds the stall.",
    "昨日，市交通委宣布，地铁十二号线一期工程已完成全线轨道铺设，预计年底前开通试运营。"
    "线路全长二十八点六公里，共设二十一座车站，串联三个行政区。",
    "量化通过降低权重或激活的数值精度来减少显存占用与访存带宽。在八比特下，"
    "每个权重仅占一个字节，相比十六位浮点减少一半；代价是引入约千分之四的量化噪声。",
]


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    llm = LLM(MODEL, max_model_len=4096)
    mr = llm.model_runner
    bm = llm.scheduler.block_manager

    stats, hooks = {}, []
    for name, mod in mr.model.named_modules():
        if not name.endswith(NAMES):
            continue
        def hook(m, inp, out, name=name):
            x = inp[0].detach()
            a = x.reshape(-1, x.shape[-1]).float().abs().amax(0)
            stats[name] = a if name not in stats else torch.maximum(stats[name], a)
        hooks.append(mod.register_forward_hook(hook))

    for text in TEXTS:
        ids = tok(text, return_tensors="pt").input_ids.cuda()[0]
        n = ids.size(0)
        pos = torch.arange(n, dtype=torch.int64, device=ids.device)
        cu = torch.tensor([0, n], dtype=torch.int32, device=ids.device)
        slot = torch.arange(n, dtype=torch.int64, device=ids.device)

        set_context(True, cu, cu, n, n, slot, None, None)
        try:
            with torch.inference_mode():
                mr.model(ids, pos)
        finally:
            reset_context()

    for h in hooks:
        h.remove()

    torch.save(stats, "calib_prefill.pt")
    print(f"共 {len(stats)} 层")
    for k in list(stats)[:4]:
        print(f"  {k:50s} K={stats[k].numel():5d} amax={float(stats[k].max()):8.2f}")


if __name__ == "__main__":
    main()
