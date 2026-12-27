import os, sys, math, torch
sys.path.insert(0, os.path.expanduser("~/nano-vllm/my-vllm"))
from transformers import AutoTokenizer
from nanovllm import LLM
from tools.ppl_engine import logits_of

MODEL = "/data/Qwen3-4B/"

HOLDOUT = [
    "第二十三条 本规定自发布之日起施行，原有的差旅管理办法同时废止。各部门应当在三十日内完成流程调整。",
    "Quantization-aware training inserts fake quantization nodes into the forward pass so the "
    "model learns to tolerate rounding error, whereas post-training quantization only adjusts "
    "scale factors after training is complete.",
    "据市统计局数据，上月社会消费品零售总额同比增长百分之六点二，其中餐饮收入增长百分之九点一，线上零售额占比达到百分之二十八点四。",
    "注意力机制的计算复杂度与序列长度的平方成正比，这使得长上下文推理的预填充阶段成为显存带宽的瓶颈。",
    "第九条 采购金额超过五十万元的，应当采用公开招标方式；五十万元以下的，可以采用询价或竞争性谈判。",
    "The KV cache grows linearly with sequence length, so serving long contexts requires "
    "careful block management to avoid fragmentation and to keep memory utilization high.",
    "会议要求，各相关部门要压实责任，确保年底前完成全部整改任务，并将整改情况书面报送市政府。",
    "混合精度训练使用半精度浮点计算前向传播，同时保留一份单精度的主权重用于参数更新，以兼顾速度与稳定性。",
    "第十五条 员工连续工作满一年不满十年的，年休假五天；满十年不满二十年的，年休假十天。",
    "Speculative decoding accelerates generation by drafting several tokens cheaply and then "
    "verifying them in a single forward pass, preserving the exact output distribution.",
    "本报记者昨日从市卫健委获悉，全市新增社区卫生服务中心十二家，覆盖人口约四十万。",
    "分块预填充把长请求切成固定大小的片段，与解码请求混合调度，从而限制单个长请求对在线延迟的阻塞。",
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
        ppls.append(math.exp(nll))
    print(f"留出集({len(HOLDOUT)}段) 平均 PPL = {sum(ppls)/len(ppls):.4f}")


if __name__ == "__main__":
    main()
