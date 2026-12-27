import os, sys
sys.path.insert(0, os.path.expanduser("~/nano-vllm/my-vllm"))
from nanovllm import LLM, SamplingParams

llm = LLM("/data/Qwen3-4B/", max_model_len=4096)
sch = llm.scheduler
print(f"spec_enabled={sch.spec_enabled} max_bs={sch.spec_max_bs} "
      f"acc_min={sch.spec_acc_min} k={sch.spec_k}")

orig = sch._should_spec
n_on = 0
def wrapped():
    global n_on
    r = orig()
    if r: n_on += 1
    print(f"  bs={len(sch.running):3d} wait={len(sch.waiting):3d} "
          f"ema={sch.spec_acc_ema:.3f} -> {'投机' if r else '普通'}")
    return r
sch._should_spec = wrapped

DOC = "《差旅报销管理办法》第七条：出差期间伙食补助为每天 120 元，不再另行报销餐费。问题：第七条规定的一天伙食补助是多少？请原样引用第七条原文作答。"
sp = SamplingParams(temperature=0.6, max_tokens=24, ignore_eos=True)
llm.generate([DOC], sp, use_tqdm=False)
print(f"\n投机步数 = {n_on} / 24")
