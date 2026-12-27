import os, sys
sys.path.insert(0, os.path.expanduser("~/nano-vllm/my-vllm"))
from nanovllm import LLM, SamplingParams

llm = LLM("/data/Qwen3-4B/", max_model_len=4096)
sp = SamplingParams(temperature=0.6, max_tokens=64, ignore_eos=True)

llm.add_request("请解释一下注意力机制是怎么工作的。", sp)
for _ in range(5):
    llm.step()

llm.add_request("请用一句话总结 Transformer 的核心思想。", sp)
print(f"注入前 running={len(llm.scheduler.running)} waiting={len(llm.scheduler.waiting)}")

steps = 0
while not llm.is_finished():
    llm.step()
    steps += 1
    assert steps < 500, "超时"
print(f"跑完，步数={steps}")
print("OK")
