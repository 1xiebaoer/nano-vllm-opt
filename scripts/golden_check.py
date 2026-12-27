import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.getenv("NANOVLLM_ROOT", ROOT))

import torch
torch._dynamo.config.cache_size_limit = 256
from nanovllm import LLM, SamplingParams

ap = argparse.ArgumentParser()
ap.add_argument("--golden", default=os.path.join(ROOT, "data", "baseline_v2.json"))
ap.add_argument("--model", default=None)
ap.add_argument("--expect", default="baseline")
ap.add_argument("--max-tokens", type=int, default=64)
args = ap.parse_args()

g = json.load(open(args.golden))
model = args.model or os.getenv("MODEL") or g.get("meta", {}).get("model") or "/data/Qwen3-4B/"
spec = os.getenv("NANOVLLM_SPEC", "0") == "1"

llm = LLM(model, max_model_len=4096)
tok = llm.tokenizer
sp = SamplingParams(temperature=1e-6, max_tokens=args.max_tokens, ignore_eos=True)

print(f"投机开关 = {'ON' if spec else 'OFF'}   模型 = {model}\n")
print(f"{'类别':<12}{'golden':>8}{'now':>6}   结果")
print("-" * 60)

ok = True
for item in g["golden"]:
    ids = llm.generate([item["prompt"]], sp, use_tqdm=False)[0]["token_ids"]
    ref = item["ids"]
    n = min(len(ids), len(ref))
    bad = next((i for i in range(n) if ids[i] != ref[i]), None)

    if bad is None and len(ids) == len(ref):
        print(f"{item['category']:<12}{len(ref):>8}{len(ids):>6}   一致")
        continue

    ok = False
    i = bad if bad is not None else n
    exp = ref[i] if i < len(ref) else "END"
    act = ids[i] if i < len(ids) else "END"
    print(f"{item['category']:<12}{len(ref):>8}{len(ids):>6}   第 {i} 个 token 起不同 "
          f"(期望 {exp}，实际 {act})")
    lo = max(0, i - 8)
    print(f"   期望: ...{tok.decode(ref[lo:i + 6])!r}")
    print(f"   实际: ...{tok.decode(ids[lo:i + 6])!r}")

print("-" * 60)
print(f"结果: {'全部一致 ✅' if ok else '存在差异 ❌'}")
sys.exit(0 if ok else 1)
