import argparse, sys, os, time
sys.path.insert(0, os.getcwd())
from nanovllm import LLM, SamplingParams

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=256)
ap.add_argument("--prompt-tokens", type=int, default=280)
ap.add_argument("--max-tokens", type=int, default=100)
a = ap.parse_args()

llm = LLM("/data/Qwen3-4B/", max_model_len=4096)

base = ("《差旅报销管理办法》第七条：出差期间伙食补助为每天 120 元，"
        "不再另行报销餐费。第八条：住宿费按实际发生额报销。")
text = (base * 30)[: a.prompt_tokens]
sp = SamplingParams(temperature=0.6, max_tokens=a.max_tokens, ignore_eos=True)

for i in range(a.n):
    llm.add_request(text + f"（副本{i}）", sp)

t0 = time.perf_counter()
while not llm.is_finished():
    llm.step()
dt = time.perf_counter() - t0

s = llm.scheduler
need = a.n * (a.prompt_tokens + a.max_tokens)
print(f"n={a.n}  每条约 {a.prompt_tokens}+{a.max_tokens} tok  "
      f"总需求 ≈ {need} tokens")
print(f"耗时 {dt:.2f}s   吞吐 {a.n*a.max_tokens/dt:.0f} tok/s   "
      f"preempt={s.preempt_count}   wasted={s.wasted_tokens}")
