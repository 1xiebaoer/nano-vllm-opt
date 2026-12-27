import os, sys, math, torch
sys.path.insert(0, os.path.expanduser("~/nano-vllm/my-vllm"))
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "/data/Qwen3-4B/"
MAX_LEN = 2048
STRIDE = 1024

TEXTS = [
    # 用和校准集同分布但【不同】的文本，避免评估污染
    "第十五条 员工出差期间的住宿标准按照职级执行，一线城市每晚不超过六百元，"
    "二线城市不超过四百元，超出部分由个人承担。交通费凭票据实报实销。",
    "The scheduler must balance two competing goals: minimizing time-to-first-token "
    "for new requests, and maximizing overall throughput for the batch. Prioritizing "
    "decoding keeps inter-token latency stable, while chunked prefill bounds the stall.",
    "昨日，市交通委宣布，地铁十二号线一期工程已完成全线轨道铺设，预计年底前开通试运营。"
    "线路全长二十八点六公里，共设二十一座车站，串联三个行政区。",
    "量化通过降低权重或激活的数值精度来减少显存占用与访存带宽。在八比特下，"
    "每个权重仅占一个字节，相比十六位浮点减少一半；代价是引入约千分之四的量化噪声。",
]


def ppl_of(model, tok, text, device):
    ids = tok(text, return_tensors="pt").input_ids.to(device)
    n = ids.size(1)
    if n < 2:
        return None
    total_nll, total_tok = 0.0, 0
    for start in range(0, n - 1, STRIDE):
        end = min(start + MAX_LEN, n)
        if end - start < 2:
            break
        chunk = ids[:, start:end]
        tgt = chunk.clone()
        if start > 0:
            tgt[:, :STRIDE] = -100          # 只计算新增部分的 loss
        with torch.no_grad():
            out = model(chunk, labels=tgt)
        cnt = (tgt != -100).sum().item()
        total_nll += out.loss.item() * cnt
        total_tok += cnt
        if end == n:
            break
    return math.exp(total_nll / total_tok) if total_tok else None


def main():
    device = "cuda"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map=device)
    model.eval()

    ppls = []
    for i, t in enumerate(TEXTS):
        p = ppl_of(model, tok, t, device)
        print(f"  text{i}: PPL = {p:.4f}")
        ppls.append(p)
    print(f"\n平均 PPL = {sum(ppls)/len(ppls):.4f}")


if __name__ == "__main__":
    main()