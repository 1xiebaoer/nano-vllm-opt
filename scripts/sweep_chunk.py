import os, re, statistics, subprocess, sys

CHUNKS = [256, 512, 1024, 2048, 4096, 8192]
REPEAT = 3
NEED_BLOCKS = 303            # 负载需要的最小块数
BENCH = os.path.expanduser("~/bench_final.py")
CWD   = os.path.expanduser("~/nano-vllm/my-vllm")

PATS = {
    "throughput": r"Throughput: ([\d.]+)tok/s",
    "max_itl":    r"最大 token 间隔: (\d+) ms",
    "late_ttft":  r"晚批短请求 TTFT: P50 (\d+) ms",
    "max_step":   r"^MAX\s+([\d.]+) ms",
    "mem":        r"峰值显存: ([\d.]+) GB",
    "blocks":     r"num_kvcache_blocks: (\d+)",
    "preempt":    r"preempt_count:\s+(\d+)",
}

def run(chunk):
    env = dict(os.environ, NANOVLLM_CHUNK=str(chunk))
    r = subprocess.run([sys.executable, BENCH], cwd=CWD, env=env,
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None, r.stderr[-800:]
    got = {}
    for k, pat in PATS.items():
        m = re.search(pat, r.stdout, re.M)
        if not m:
            return None, r.stdout[-1200:]
        got[k] = float(m.group(1))
    return got, ""

def once(chunk):
    for attempt in range(3):
        got, err = run(chunk)
        if got is None:
            print(f"[chunk={chunk}] 第{attempt+1}次运行失败：\n{err}")
            continue
        if got["blocks"] >= NEED_BLOCKS and got["preempt"] == 0:
            return got
        print(f"[chunk={chunk}] 第{attempt+1}次不干净：blocks={got['blocks']:.0f} "
              f"preempt={got['preempt']:.0f}，重试")
    sys.exit(f"[chunk={chunk}] 连续 3 次都不干净，池子太小，需要缩负载或提高 util")

print(f"\n{'chunk':>6} {'吞吐tok/s':>10} {'最大停顿ms':>11} {'晚批TTFTms':>11} "
      f"{'MAX步ms':>9} {'显存GB':>8} {'块数':>6}")
print("-" * 72)
for c in CHUNKS:
    runs = [once(c) for _ in range(REPEAT)]
    med = {k: statistics.median([x[k] for x in runs]) for k in runs[0]}
    print(f"{c:>6} {med['throughput']:>10.1f} {med['max_itl']:>11.0f} "
          f"{med['late_ttft']:>11.0f} {med['max_step']:>9.1f} "
          f"{med['mem']:>8.2f} {med['blocks']:>6.0f}")
