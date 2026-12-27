import argparse, os, sys, collections

HERE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getenv("NANOVLLM_ROOT", HERE_ROOT))
import torch
from nanovllm import LLM, SamplingParams
from torch.profiler import profile, ProfilerActivity

ap = argparse.ArgumentParser()
ap.add_argument("--bs", type=int, default=1)
ap.add_argument("--steps", type=int, default=20)
ap.add_argument("--eager", action="store_true")
ap.add_argument("--spec", action="store_true")
ap.add_argument("--prefill", action="store_true")
ap.add_argument("--rows", type=int, default=20)
a = ap.parse_args()

if a.spec: os.environ["NANOVLLM_SPEC"] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL = os.getenv("MODEL", "/data/Qwen3-4B/")
LONG_PROMPT = os.getenv("LONG_PROMPT", os.path.join(ROOT, "data", "long_prompt.txt"))

PROMPT = open(LONG_PROMPT, encoding="utf-8").read()[:12000]

llm = LLM(MODEL, max_model_len=4096, enforce_eager=a.eager)
sp = SamplingParams(temperature=0.6, max_tokens=64, ignore_eos=True)

for i in range(a.bs):
    llm.add_request(PROMPT + f"（副本{i}）", sp)

if a.prefill:
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        llm.step()                       # 第一步就是 prefill
    label = "prefill"
else:
    n = 0
    while llm.scheduler.waiting and n < 200:
        llm.step(); n += 1
    for _ in range(3):                   # 预热 decode（含 compile）
        llm.step()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(a.steps):
            llm.step()
    label = f"{a.steps} decode steps"

tag = ("eager" if a.eager else "graph") + ("+spec" if a.spec else "")
print(f"\n===== bs={a.bs} / {tag} / {label} =====")
print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=a.rows))

def st(e):
    return getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0)

def bucket(name):
    n = name.lower()
    if n.startswith("triton_"):
        if "red" in n: return "triton-reduce (norm/softmax)"
        return "triton-pointwise (compile)"
    if "flash" in n or "fmha" in n or "attention" in n: return "attention"
    if "softmax" in n or "argmax" in n or "multinomial" in n or "exponential" in n or "sort" in n: return "sampler"
    if "cutlass" in n or "nvjet" in n or "gemm" in n or "gemv" in n or "matmul" in n: return "GEMM"
    if "memcpy" in n or "memset" in n: return "memcpy"
    if "elementwise" in n or "vectorized" in n: return "elementwise"
    if "reduce" in n: return "reduce"
    return "other : " + name[:38]

cats = collections.Counter()
total = 0.0
for e in prof.key_averages():
    t = st(e)
    if t and t > 0:
        total += t
        cats[bucket(e.key)] += t

print("\n===== 按类别聚合 =====")
for k, v in sorted(cats.items(), key=lambda x: -x[1]):
    print(f"{k:<32}{v/1000:>9.2f} ms{v/max(total,1)*100:>7.1f}%")
print(f"{'合计':<32}{total/1000:>9.2f} ms")
