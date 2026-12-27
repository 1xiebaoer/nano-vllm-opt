import argparse, os, sys, time
sys.path.insert(0, os.getcwd())

import torch
from nanovllm import LLM, SamplingParams
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.engine.sequence import Sequence


def pct(xs, q):
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int((len(xs) - 1) * q))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("/data/Qwen3-4B/"))
    ap.add_argument("--num-early", type=int, default=200)
    ap.add_argument("--num-late", type=int, default=55)
    ap.add_argument("--long-len", type=int, default=12000)
    ap.add_argument("--max-tokens", type=int, default=100)
    ap.add_argument("--warm-steps", type=int, default=20)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    ttft, finish, steps, rec = {}, {}, [], {}
    _ap, _sch, _step = Sequence.append_token, Scheduler.schedule, LLMEngine.step

    def append_token(self, tok):
        ttft.setdefault(self.seq_id, time.perf_counter())
        return _ap(self, tok)

    def schedule(self):
        seqs, ip = _sch(self)
        rec["dec"] = sum(1 for s in seqs if not s.is_prefill)
        rec["pre"] = sum(s.num_scheduled_tokens for s in seqs if s.is_prefill)
        return seqs, ip

    def step(self):
        t0 = time.perf_counter()
        out, n = _step(self)
        t1 = time.perf_counter()
        steps.append({"t": t0, "dur": t1 - t0,
                      "dec": rec.get("dec", 0), "pre": rec.get("pre", 0)})
        for sid, _ in out:
            finish.setdefault(sid, t1)
        return out, n

    Sequence.append_token, Scheduler.schedule, LLMEngine.step = append_token, schedule, step

    llm = LLM(args.model, max_model_len=max(16384, args.long_len + 2048),
              gpu_memory_utilization=0.90)
    sp  = SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=args.max_tokens)
    wsp = SamplingParams(temperature=0.6, max_tokens=2)

    llm.generate([[99] * 10, [98] * 3000], [wsp, wsp], use_tqdm=False)   # 预热
    ttft.clear(); finish.clear(); steps.clear()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()

    def add(n, tok):
        ids = []
        for _ in range(n):
            llm.add_request([tok] * 10, sp)
            ids.append(llm.scheduler.waiting[-1].seq_id)
        return ids

    t_start = time.perf_counter()
    early = add(args.num_early, 5678)
    for _ in range(args.warm_steps):
        llm.step()

    t_inject = time.perf_counter()
    llm.add_request([1234] * args.long_len, sp)
    long_id = llm.scheduler.waiting[-1].seq_id
    late = add(args.num_late, 4321)

    while not llm.is_finished():
        llm.step()
    wall = time.perf_counter() - t_start

    total = (args.num_early + args.num_late + 1) * args.max_tokens
    print(f"Total: {total}tok, Time: {wall:.2f}s, Throughput: {total / wall:.2f}tok/s")

    # ---------- 原有：显存/调度压力 ----------
    print(f"\n=========================================")
    print(f"🔥 显存压力测试结果:")
    print(f"num_kvcache_blocks: {llm.model_runner.config.num_kvcache_blocks}")
    print(f"preempt_count:      {llm.scheduler.preempt_count} 次")
    print(f"wasted_tokens:      {llm.scheduler.wasted_tokens} tokens (被废弃重算的已生成 token)")
    print(f"=========================================")

    # ---------- 步延迟 ----------
    dec = [s["dur"] for s in steps if s["dec"] > 0 and s["pre"] == 0]
    pre = [s["dur"] for s in steps if s["pre"] > 0]
    allt = [s["dur"] for s in steps]
    print(f"\n=========================================")
    print(f"⏱ 步延迟 (Step Latency)")
    print(f"步数: {len(steps)}  (纯decode {len(dec)} / prefill或混合 {len(pre)})")
    print(f"纯decode 步: 均值 {sum(dec)/max(len(dec),1)*1000:.1f} ms")
    print(f"prefill步  : 均值 {sum(pre)/max(len(pre),1)*1000:.1f} ms  "
          f"最慢 {max(pre)*1000 if pre else 0:.1f} ms")
    print(f"P50  {pct(allt,0.50)*1000:.1f} ms")
    print(f"P90  {pct(allt,0.90)*1000:.1f} ms")
    print(f"P99  {pct(allt,0.99)*1000:.1f} ms")
    print(f"P999 {pct(allt,0.999)*1000:.1f} ms")
    print(f"MAX  {max(allt)*1000:.1f} ms   ← 关键指标（最慢一步）")
    print(f"=========================================")

    # ---------- 阻塞 / 首字 ----------
    after = [s for s in steps if s["t"] >= t_inject]
    gaps = sorted(after[i]["t"] - after[i-1]["t"]
                  for i in range(1, len(after)) if after[i]["dec"] > 0)
    early_ttft = [ttft[i] - t_start for i in early]
    late_ttft  = [ttft[i] - t_inject for i in late]
    print(f"\n=========================================")
    print(f"⏱ 阻塞 / 首字时间")
    print(f"早批短请求 最大 token 间隔: {gaps[-1]*1000:.0f} ms   ← 核心收益")
    print(f"早批短请求 TTFT: P50 {pct(early_ttft,0.5)*1000:.0f} ms")
    print(f"晚批短请求 TTFT: P50 {pct(late_ttft,0.5)*1000:.0f} ms  "
          f"MAX {max(late_ttft)*1000:.0f} ms")
    print(f"长请求     TTFT: {(ttft[long_id]-t_inject)*1000:.0f} ms")
    print(f"注入后: 纯prefill步 {sum(1 for x in after if x['dec']==0 and x['pre'])}"
          f" / 混合步 {sum(1 for x in after if x['dec'] and x['pre'])}")
    print(f"=========================================")

    # ---------- 请求端到端延迟 ----------
    all_lat = [v - t_start for v in finish.values()]
    early_lat = [finish[i] - t_start for i in early]
    late_lat  = [finish[i] - t_start for i in late]
    print(f"\n=========================================")
    print(f"⏱ 请求端到端延迟 ({len(all_lat)} 条已完成)")
    print(f"早批短 P50 {pct(early_lat,0.5):.2f}s   晚批短 P50 {pct(late_lat,0.5):.2f}s")
    print(f"全部   P50 {pct(all_lat,0.5):.2f}s  P90 {pct(all_lat,0.9):.2f}s  "
          f"P99 {pct(all_lat,0.99):.2f}s  最长 {max(all_lat):.2f}s")
    print(f"=========================================")

    print(f"\n💾 峰值显存: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    if args.label:
        print(f"🏷  {args.label}")
    print()


if __name__ == "__main__":
    main()
