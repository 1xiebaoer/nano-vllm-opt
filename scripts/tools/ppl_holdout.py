import os, sys, math, torch
sys.path.insert(0, os.path.expanduser("~/nano-vllm/my-vllm"))
from transformers import AutoTokenizer
from nanovllm import LLM
from tools.ppl_engine import logits_of

MODEL = "/data/Qwen3-4B/"

# ★ 这 4 段【没有】参与任何校准
HOLDOUT = [
    "第二十三条 本规定自发布之日起施行，原有的差旅管理办法同时废止。"
    "各部门应当在本规定施行后三十日内完成内部流程的调整与备案。",

    "Quantization-aware training inserts fake quantization nodes into the forward "
    "pass so that the model learns to tolerate the rounding error during fine-tuning, "
    "whereas post-training quantization only adjusts the scale factors after training.",

    "据市统计局数据，上月社会消费品零售总额同比增长百分之六点二，其中餐饮收入增长百分之九点一，"
    "线上零售额占比继续提升，达到百分之二十八点四。",

    "注意力机制的计算复杂度与序列长度的平方成正比，这使得长上下文推理的预填充阶段成为显存带宽的瓶颈。"
    "分块预填充通过把长请求切成固定大小的片段来缓解这一问题。",
]


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    llm = LLM(MODEL, max_model_len=4096)

    ppls = []
    for i, text in enumerate(HOLDOUT):
        ids = tok(text, return_tensors="pt").input_ids.cuda()
        logits = logits_of(llm, ids[0])

        lp = torch.log_softmax(logits[:-1].float(), dim=-1)
        tgt = ids[0, 1:]
        nll = -lp[torch.arange(len(tgt), device=tgt.device), tgt].mean().item()
        p = math.exp(nll)
        print(f"  holdout{i} (n={ids.size(1)}): PPL = {p:.4f}")
        ppls.append(p)

    print(f"\n留出集平均 PPL = {sum(ppls)/len(ppls):.4f}")


if __name__ == "__main__":
    main()
