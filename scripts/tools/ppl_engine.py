import os, sys, math, torch
sys.path.insert(0, os.path.expanduser("~/nano-vllm/my-vllm"))

from transformers import AutoTokenizer
from nanovllm import LLM
from nanovllm.utils.context import set_context, reset_context
from nanovllm.layers.w8a8 import w8a8_linear

MODEL = "/data/Qwen3-4B/"

TEXTS = [
    "第十五条 员工出差期间的住宿标准按照职级执行，一线城市每晚不超过六百元，"
    "二线城市不超过四百元，超出部分由个人承担。交通费凭票据实报销。",

    "The scheduler must balance two competing goals: minimizing time-to-first-token "
    "for new requests, and maximizing overall throughput for the batch. Prioritizing "
    "decoding keeps inter-token latency stable, while chunked prefill bounds the stall "
    "caused by long prompts.",

    "昨日，市交通委宣布，地铁十二号线一期工程已完成全线轨道铺设，预计年底前开通试运营。"
    "线路全长二十八点六公里，共设二十一座车站，串联三个行政区。",

    "量化通过降低权重或激活的数值精度来减少显存占用与访存带宽。在八比特下，"
    "每个权重仅占一个字节，相比十六位浮点减少一半；代价是引入约千分之四的量化噪声，"
    "通常需要用校准数据来评估其对模型质量的实际影响。",
]


def logits_of(llm, ids):
    """ids: 一维 [n] -> logits [n, vocab]（绕开 lm_head 的 prefill gather）"""
    import torch.nn.functional as F
    mr = llm.model_runner
    n = ids.size(0)
    positions = torch.arange(n, dtype=torch.int64, device=ids.device)
    cu = torch.tensor([0, n], dtype=torch.int32, device=ids.device)
    slot = torch.arange(n, dtype=torch.int64, device=ids.device)

    set_context(True, cu, cu, n, n, slot, None, None)
    try:
        with torch.inference_mode():
            hidden = mr.model(ids, positions)
            head = mr.model.lm_head
            if hasattr(head, "qweight"):
                return w8a8_linear(hidden, head.qweight, head.scale, inv_s=None)
            return F.linear(hidden, head.weight)
    finally:
        reset_context()


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    llm = LLM(MODEL, max_model_len=4096)

    ppls = []
    for i, text in enumerate(TEXTS):
        ids = tok(text, return_tensors="pt").input_ids.cuda()
        n = ids.size(1)

        logits = logits_of(llm, ids[0])
        print(f"  text{i}: logits={tuple(logits.shape)}", flush=True)

        lp = torch.log_softmax(logits[:-1].float(), dim=-1)
        tgt = ids[0, 1:]
        nll = -lp[torch.arange(len(tgt), device=tgt.device), tgt].mean().item()

        p = math.exp(nll)
        print(f"  text{i} (n={n}): PPL = {p:.4f}")
        ppls.append(p)

    print(f"\n平均 PPL = {sum(ppls)/len(ppls):.4f}")


if __name__ == "__main__":
    main()
