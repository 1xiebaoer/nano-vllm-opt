import os, sys, time, statistics
sys.path.insert(0, os.path.expanduser("~/nano-vllm/my-vllm"))
import torch
from nanovllm import LLM, SamplingParams

PROMPTS = [
 ("translate","请把下面这段话翻译成英文：这个调度器会优先处理解码请求，只有在解码队列为空时才会安排新的预填充任务，因此长文本不会阻塞已经在生成的短请求。"),
 ("docqa","《差旅报销管理办法》第七条：出差期间伙食补助为每天 120 元，不再另行报销餐费。问题：第七条规定的一天伙食补助是多少？请原样引用第七条原文作答。"),
 ("summary","新闻稿：昨日，市交通委宣布，地铁 12 号线一期工程已于本月完成全线轨道铺设，预计将在今年年底前开通试运营。该线路全长 28.6 公里，共设 21 座车站。请用一句话总结。"),
 ("chat","请解释一下 Transformer 里的注意力机制是怎么工作的。"),
]
MAXTOK = 128

llm = LLM("/data/Qwen3-4B/", max_model_len=4096)
sp = SamplingParams(temperature=0.6, max_tokens=MAXTOK, ignore_eos=True)

# 预热（不同内容）
llm.generate(["热身：请用一句话介绍你自己。"], SamplingParams(temperature=0.6, max_tokens=16, ignore_eos=True), use_tqdm=False)

print(f"投机开关 = {'ON' if os.getenv('NANOVLLM_SPEC','0')=='1' else 'OFF'}")
print(f"{'类别':<12}{'tok/s':>9}{'耗时':>9}")
print("-" * 32)
for cat, p in PROMPTS:
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        llm.generate([p], sp, use_tqdm=False)
        ts.append(time.perf_counter() - t0)
    med = statistics.median(ts)
    print(f"{cat:<12}{MAXTOK/med:>9.1f}{med:>8.2f}s")
