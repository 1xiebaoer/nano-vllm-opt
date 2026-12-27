"""为 W8A8 生成一份金标准 token 序列，供 golden_check.py 做逐 token 比对。

用法：
    export MODEL=/path/to/Qwen3-4B
    NANOVLLM_W8=1 python scripts/make_w8_golden.py
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.getenv("NANOVLLM_ROOT", ROOT))

import torch
from nanovllm import LLM, SamplingParams

MODEL = os.getenv("MODEL", "/data/Qwen3-4B/")
SRC = os.getenv("SRC_GOLDEN", os.path.join(ROOT, "data", "baseline_v2.json"))
DST = os.getenv("DST_GOLDEN", os.path.join(ROOT, "data", "baseline_w8a8.json"))

src = json.load(open(SRC, encoding="utf-8"))["golden"]
llm = LLM(MODEL, max_model_len=4096)
sp = SamplingParams(temperature=1e-6, max_tokens=64, ignore_eos=True)

out = []
for it in src:
    ids = llm.generate([it["prompt"]], sp, use_tqdm=False)[0]["token_ids"]
    out.append({"category": it["category"], "prompt": it["prompt"], "ids": ids})

json.dump({"meta": {"model": MODEL}, "golden": out},
          open(DST, "w", encoding="utf-8"), ensure_ascii=False)
print(f"saved {DST}")
