"""离线评估 N-gram 投机解码：只看轨迹，不碰 GPU。

输入：dump_trace.py 生成的 traces.jsonl（每条含 prompt_token_ids / output_token_ids）
输出：每步能接受多少个 draft、接受长度分布、不同代价模型下的加速比。

用法:
    python tools/ngram_probe.py traces.jsonl
    python tools/ngram_probe.py traces.jsonl --by-category --show-text 80
    python tools/ngram_probe.py traces.jsonl --n 2 3 4 --k 2 4 6 --json probe.json

判读方法（重点）:
    alpha = 「多算 1 个 draft token」相对「一次普通 decode」的耗时占比
            alpha≈0.10 : 低并发、等带宽（bs=1~2）
            alpha≈0.25 : bs=4 左右
            alpha≈1.00 : 算力打满（bs>=64）
    alpha_breakeven = 收益与亏损的分界线，只有真实 alpha 低于它才有加速。

起草规则（重要，决定了结果是否可信）:
    只在「续写空间足够 k 个 token」的历史位置里找匹配，即 p + n + k <= cur。
    这样草案永远是满长度 k，且永远不会读到 cur 之后的 token（否则命中率是假的）。
    找不到这样的位置时，这一步退化成普通 decode，不产生投机开销。
"""

import argparse
import json
import sys
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path


def load_traces(path: Path):
    traces = []
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        raw = json.loads(text)
    else:
        raw = [json.loads(line) for line in text.splitlines() if line.strip()]
    for r in raw:
        p = r.get("prompt_token_ids") or []
        o = r.get("output_token_ids") or []
        if not o:
            continue
        traces.append({
            "category": r.get("category", "custom"),
            "prompt": list(p),
            "output": list(o),
            "text": r.get("output_text", ""),
        })
    return traces


def build_positions(ctx, n):
    """ngram -> 升序的出现起始位置列表。只用于离线查表，选取时仍会限制 p+n+k<=cur。"""
    pos = defaultdict(list)
    for p in range(len(ctx) - n + 1):
        pos[tuple(ctx[p:p + n])].append(p)
    return pos


def simulate(trace, n: int, k: int):
    """模拟「边生成边用 N-gram 起草」。

    返回 (accepted_list, draft_steps, plain_steps, total_tokens)
    """
    prompt, output = trace["prompt"], trace["output"]
    ctx = prompt + output
    plen = len(prompt)
    total = len(output)
    positions = build_positions(ctx, n)

    accepted = []
    draft_steps = 0
    plain_steps = 0
    pos = 0
    while pos < total:
        cur = plen + pos
        draft = []
        # 需要 cur >= n + k，才能保证「草案的 k 个 token 全部落在 cur 之前」
        if cur >= n + k:
            lst = positions.get(tuple(ctx[cur - n:cur]))
            if lst:
                idx = bisect_right(lst, cur - n - k) - 1
                if idx >= 0:
                    start = lst[idx] + n
                    draft = ctx[start:start + k]

        if draft:
            draft_steps += 1
        else:
            plain_steps += 1

        a = 0
        limit = min(k, len(draft), total - pos)
        while a < limit and draft[a] == output[pos + a]:
            a += 1
        if draft:
            accepted.append(a)
        pos = min(pos + a + 1, total)   # 接受的 draft + 1 个 bonus token

    return accepted, draft_steps, plain_steps, total


def _hist(accepted, k):
    h = [0] * (k + 1)
    for a in accepted:
        h[min(a, k)] += 1
    return h


def finalize(d, k):
    total = max(d["total_tokens"], 1)
    steps = max(d["steps"], 1)
    ds = max(d["draft_steps"], 1)
    return {
        "total_tokens": int(d["total_tokens"]),
        "draft_steps": int(d["draft_steps"]),
        "plain_steps": int(d["plain_steps"]),
        "mean_accepted": d["accepted_tokens"] / ds,
        "accept_rate": d["accepted_tokens"] / (k * ds),
        "tokens_per_step": total / steps,
        # (total - steps) / (k * draft_steps)
        "alpha_breakeven": d["accepted_tokens"] / (k * ds),
        "hist": d["hist"],
    }


def evaluate(traces, n, k):
    keys = ("total_tokens", "steps", "draft_steps", "plain_steps", "accepted_tokens")
    per_cat = defaultdict(list)
    agg = {key: 0 for key in keys}
    agg["hist"] = [0] * (k + 1)
    cat_hist = defaultdict(lambda: [0] * (k + 1))

    for t in traces:
        accepted, ds, ps, total = simulate(t, n, k)
        h = _hist(accepted, k)
        item = {
            "total_tokens": total,
            "steps": ds + ps,
            "draft_steps": ds,
            "plain_steps": ps,
            "accepted_tokens": sum(accepted),
            "hist": h,
        }
        per_cat[t["category"]].append(item)
        for key in keys:
            agg[key] += item[key]
        for i, c in enumerate(h):
            agg["hist"][i] += c
            cat_hist[t["category"]][i] += c

    cats = {}
    for c, items in per_cat.items():
        merged = {key: sum(it[key] for it in items) for key in keys}
        merged["hist"] = cat_hist[c]
        cats[c] = finalize(merged, k)

    return {"n": n, "k": k, "overall": finalize(agg, k), "categories": cats}


def speedup(stat, alpha, k):
    """cost 以「一次普通 decode 的耗时」为单位；命中 n-gram 的步按 1 + alpha*k 计。"""
    if stat["total_tokens"] == 0:
        return 0.0
    cost = stat["plain_steps"] * 1.0 + stat["draft_steps"] * (1.0 + alpha * k)
    return stat["total_tokens"] / cost if cost > 0 else 0.0


def fmt_hist(hist, limit=8):
    return " ".join(f"{i}:{c}" for i, c in enumerate(hist[:limit]) if c)


def print_block(results, alphas, title=None, only_cat=None):
    if title:
        print(f"\n--- {title} ---")
    head = (f"{'n':>2} {'k':>2} | {'命中步':>6} {'普通步':>6} | {'平均接受':>7} {'接受率':>6} | "
            + " ".join(f"a={a:<4}" for a in alphas) + " | 盈亏平衡")
    print(head)
    print("-" * len(head))
    for r in results:
        st = r["overall"] if only_cat is None else r["categories"].get(only_cat)
        if not st:
            continue
        cells = " ".join(f"{speedup(st, a, r['k']):>5.2f}x" for a in alphas)
        print(f"{r['n']:>2} {r['k']:>2} | {st['draft_steps']:>6} {st['plain_steps']:>6} | "
              f"{st['mean_accepted']:>7.2f} {st['accept_rate']:>6.1%} | {cells} | {st['alpha_breakeven']:.3f}")


def main():
    # Windows 控制台默认 GBK，中文表格会乱码；服务器上无副作用
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    ap = argparse.ArgumentParser()
    ap.add_argument("trace", type=Path)
    ap.add_argument("--n", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--k", type=int, nargs="+", default=[2, 4, 6])
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.10, 0.25, 0.50, 1.00])
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--by-category", action="store_true", help="按类别分别打印")
    ap.add_argument("--show-text", type=int, default=0, metavar="N",
                    help="打印每条轨迹正文的前 N 个字符，用来确认模型到底在写什么")
    args = ap.parse_args()

    traces = load_traces(args.trace)
    if not traces:
        print(f"{args.trace} 里没有可用的轨迹")
        sys.exit(1)

    print(f"轨迹 {len(traces)} 条，共 {sum(len(t['output']) for t in traces)} 个生成 token")
    if args.show_text:
        print()
        for t in traces:
            body = t["text"] or "<jsonl 里没有 output_text>"
            body = body.replace("\n", "\\n")
            print(f"[{t['category']}] {len(t['output'])} tok: {body[:args.show_text]}")

    results = [evaluate(traces, n, k) for n in args.n for k in args.k]
    print_block(results, args.alpha)
    print("接受长度分布(总体): " + " | ".join(
        f"n={r['n']},k={r['k']}: {fmt_hist(r['overall']['hist'])}" for r in results
    ))

    if args.by_category:
        for c in sorted({c for r in results for c in r["categories"]}):
            print_block(results, args.alpha, title=c, only_cat=c)

    best = max(results, key=lambda r: r["overall"]["alpha_breakeven"])
    o = best["overall"]
    print(f"\n盈亏平衡最好的组合: n={best['n']}, k={best['k']}")
    print(f"  平均每步接受 {o['mean_accepted']:.2f} 个 draft，接受率 {o['accept_rate']:.1%}，"
          f"每步产出 {o['tokens_per_step']:.2f} 个 token")
    for a in args.alpha:
        print(f"  alpha={a:.2f} → {speedup(o, a, best['k']):.2f}x", end="")
    print()
    print(f"  只要「多算 1 个 token 的耗时占比」< {o['alpha_breakeven']:.2f} 就能加速")
    print("\n判读: alpha_breakeven < 0.10 基本没戏 / 0.10~0.30 只在低并发可用 / > 0.30 值得做")

    if args.json:
        args.json.write_text(json.dumps({"alpha": args.alpha, "results": results},
                                        ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"明细已写入 {args.json}")


if __name__ == "__main__":
    main()
