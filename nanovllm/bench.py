import argparse
import os
import sys
import time
from random import randint, seed

sys.path.insert(0, os.getcwd())          # 保证 import 的是当前目录的 nanovllm

import torch
from nanovllm import LLM, SamplingParams
from nanovllm.engine.llm_engine import LLMEngine


def pct(xs, q):
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int((len(xs) - 1) * q))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("/data/Qwen3-4B/"))
    ap.add_argument("--num-seqs", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=100)
    ap.add_argument("--mode", choices=["mixed", "random", "short"], default="mixed",
                    help="mixed=1长+255短(原 bench); random=随机长度; short=全短")
    ap.add_argument("--budget", type=int, default=None, help="max_num_batched_tokens")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    # ---------- 逐步计时 + 记录每条请求的完成时刻 ----------
    steps = []      # [(耗时, num_tokens)]
    finish = {}     # seq_id -> 完成时刻

    _orig_step = LLMEngine.step
    def step(self):
        t0 = time.perf_counter()
        out, n = _orig_step(self)
        steps.append((time.perf_counter() - t0, n))
        now = time.perf_counter()
        for sid, _ in out:
            finish.setdefault(sid, now)
        return out, n
    LLMEngine.step = step

    seed(0)
    kw = dict(enforce_eager=False, max_model_len=4096)
    if args.budget:
        kw["max_num_batched_tokens"] = args.budget
    llm = LLM(args.model, **kw)

    if args.mode == "mixed":
        prompts = [[1234] * 3000] + [[5678] * 10 for _ in range(args.num_seqs - 1)]
    elif args.mode == "short":
        prompts = [[randint(0, 10000) for _ in range(10)] for _ in range(args.num_seqs)]
    else:
        prompts = [[randint(0, 10000) for _ in range(randint(100, 1024))]
                   for _ in range(args.num_seqs)]
    sps = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=args.max_tokens)
           for _ in range(args.num_seqs)]

    # ---------- 预热 ----------
    llm.generate(["Benchmark:"], SamplingParams(max_tokens=8))
    steps.clear()
    finish.clear()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # ---------- 正式计时 ----------
    t_start = time.perf_counter()
    llm.generate(prompts, sps, use_tqdm=False)
    t_total = time.perf_counter() - t_start

    total_tokens = sum(sp.max_tokens for sp in sps)
    throughput = total_tokens / t_total
    print(f"Total: {total_tokens}tok, Time: {t_total:.2f}s, Throughput: {throughput:.2f}tok/s")

    # ---------- 原有：显存/调度压力 ----------
    print(f"\n=========================================")
    print(f"🔥 显存压力测试结果:")
    print(f"num_kvcache_blocks: {llm.model_runner.config.num_kvcache_blocks}")
    print(f"preempt_count:      {llm.scheduler.preempt_count} 次")
    print(f"wasted_tokens:      {llm.scheduler.wasted_tokens} tokens (被废弃重算的已生成 token)")
    print(f"=========================================")

    # ---------- 新增：步延迟 ----------
    dec = [d for d, n in steps if n < 0]        # 纯 decode 步
    pre = [d for d, n in steps if n >= 0]       # prefill / 混合步
    allt = [d for d, _ in steps]
    print(f"\n=========================================")
    print(f"⏱ 步延迟 (Step Latency)")
    print(f"步数: {len(steps)}  (decode {len(dec)} / prefill {len(pre)})")
    print(f"decode  步: 均值 {sum(dec)/max(len(dec),1)*1000:.1f} ms")
    print(f"prefill 步: 均值 {sum(pre)/max(len(pre),1)*1000:.1f} ms  "
          f"最慢 {max(pre)*1000 if pre else 0:.1f} ms")
    print(f"P50  {pct(allt, 0.50)*1000:.1f} ms")
    print(f"P90  {pct(allt, 0.90)*1000:.1f} ms")
    print(f"P99  {pct(allt, 0.99)*1000:.1f} ms")
    print(f"P999 {pct(allt, 0.999)*1000:.1f} ms   ← 关键指标")
    print(f"=========================================")

    # ---------- 新增：请求端到端延迟 ----------
    lats = [v - t_start for v in finish.values()]
    print(f"\n=========================================")
    print(f"⏱ 请求端到端延迟 ({len(lats)} 条已完成)")
    print(f"P50  {pct(lats, 0.50):.2f} s")
    print(f"P90  {pct(lats, 0.90):.2f} s")
    print(f"P99  {pct(lats, 0.99):.2f} s")
    print(f"最长 {max(lats) if lats else 0:.2f} s")
    print(f"=========================================")

    # ---------- 新增：峰值显存 ----------
    print(f"\n💾 峰值显存: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    if args.label:
        print(f"🏷  {args.label}")
    print()


if __name__ == "__main__":
    main()