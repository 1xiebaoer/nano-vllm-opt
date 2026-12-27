import argparse, json, os, sys, time, statistics
sys.path.insert(0, os.path.expanduser("~/nano-vllm/my-vllm"))
from nanovllm import LLM, SamplingParams

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=4)
ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--max-tokens", type=int, default=128)
ap.add_argument("--greedy", action="store_true", help="T=1e-6，用于逐 token 比对")
ap.add_argument("--mix", action="store_true", help="docqa/chat 混合，强制走 padding 分支")
ap.add_argument("--dump", default=None)
a = ap.parse_args()

DOCQA = ("《差旅报销管理办法》第七条：出差期间伙食补助为每天 120 元，"
         "不再另行报销餐费。问题：第七条规定的一天伙食补助是多少？请原样引用第七条原文作答。")
CHAT  = "请解释一下 Transformer 里的注意力机制是怎么工作的。"

if a.mix:
    prompts = [(DOCQA if i % 2 == 0 else CHAT) + f"（副本{i}）" for i in range(a.n)]
else:
    prompts = [DOCQA + f"（副本{i}）" for i in range(a.n)]

llm = LLM("/data/Qwen3-4B/", max_model_len=4096)
sp = SamplingParams(temperature=1e-6 if a.greedy else 0.6,
                    max_tokens=a.max_tokens, ignore_eos=True)

# 预热用完全不同的文本，避免前缀缓存影响第一条
llm.generate(["热身：请用一句话介绍你自己。"],
             SamplingParams(temperature=0.6, max_tokens=8, ignore_eos=True), use_tqdm=False)

ts, ids = [], None
for _ in range(a.runs):
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sp, use_tqdm=False)
    ts.append(time.perf_counter() - t0)
    ids = [o["token_ids"] for o in outs]

med = statistics.median(ts)
tot = a.n * a.max_tokens
print(f"n={a.n} {'greedy' if a.greedy else 'T=0.6'} {'mix' if a.mix else 'docqa'}  "
      f"中位 {med:.2f}s  吞吐 {tot/med:.1f} tok/s  每流 {tot/med/a.n:.1f} tok/s")

if a.dump:
    json.dump({"n": a.n, "mix": a.mix, "med": med, "ids": ids}, open(a.dump, "w"))
    print("已写", a.dump)
