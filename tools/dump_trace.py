"""在 GPU 服务器上运行：用真实 prompt 生成 token 轨迹，供 ngram_probe.py 离线分析。

它只做一件事：把「prompt 的 token ids」和「模型真实生成的 token ids」一起存成 JSONL。
不涉及任何投机解码逻辑，不碰引擎，跑完就能删。

用法（在 ~/nano-vllm/my-vllm 目录下）:
    python tools/dump_trace.py                       # 用内置的 6 条真实 prompt
    python tools/dump_trace.py --out traces.jsonl --temperature 0.6 --max-tokens 128
    python tools/dump_trace.py --prompts my.json     # 换成你自己的 [{"category":..,"text":..}, ...]

跑完把 traces.jsonl 拷回本地（或直接在服务器上）跑:
    python tools/ngram_probe.py traces.jsonl
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanovllm import LLM, SamplingParams  # noqa: E402


# 注意：这些 prompt 是"有抄写需求"的真实场景，不是随机 token。
#   code / docqa : 输出会大段复制输入（N-gram 的主场）
#   summary       : 部分复用措辞
#   translate     : 中等重叠
#   chat          : 自由生成，几乎不抄（负面对照，用来看上界有多虚）
# 你最终应该换成自己业务里的真实 prompt，这里只是一份能立刻跑起来的基线。
PROMPTS = [
    {
        "category": "code",
        "text": (
            "import json\n"
            "from typing import Any\n"
            "\n"
            "def load_config(path: str) -> dict[str, Any]:\n"
            "    \"\"\"Load a JSON config file from disk and return it as a dict.\"\"\"\n"
            "    with open(path, \"r\", encoding=\"utf-8\") as f:\n"
            "        return json.load(f)\n"
            "\n"
            "def save_config(path: str, config: dict[str, Any]) -> None:\n"
            "    \"\"\"Save a dict as a JSON config file on disk.\"\"\"\n"
            "    with open(path, \"w\", encoding=\"utf-8\") as f:\n"
            "        json.dump(config, f, indent=2)\n"
            "\n"
            "def merge_config(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:\n"
            "    \"\"\"Merge two config dicts, override wins on conflicts.\"\"\"\n"
            "    out = dict(base)\n"
            "    out.update(override)\n"
            "    return out\n"
            "\n"
            "# 请按照上面的风格，继续补充一个 rename_config 函数，包含 docstring、参数和实现。\n"
        ),
    },
    {
        "category": "docqa",
        "text": (
            "《差旅报销管理办法》第三章 第五条：员工出差住宿费上限为一线城市每晚 600 元，"
            "二线城市每晚 400 元，其他城市每晚 300 元。第六条：市内交通费按实际发生额报销，"
            "单次不超过 100 元。第七条：出差期间伙食补助为每天 120 元，不再另行报销餐费。\n"
            "问题：第七条规定的一天伙食补助是多少？请原样引用第七条原文作答。\n"
            "答：\n"
        ),
    },
    {
        "category": "summary",
        "text": (
            "新闻稿：昨日，市交通委宣布，地铁 12 号线一期工程已于本月完成全线轨道铺设，"
            "预计将在今年年底前开通试运营。该线路全长 28.6 公里，共设 21 座车站，"
            "串联起城西科技园区、老城区商业中心与东部交通枢纽。开通后，"
            "从科技园区到东部枢纽的通勤时间将由目前的 75 分钟缩短至 40 分钟左右。"
            "交通委表示，后续还将推进 12 号线二期工程的前期工作。\n"
            "请用一句话总结上面这段新闻。\n"
        ),
    },
    {
        "category": "translate",
        "text": (
            "请把下面这段话翻译成英文：\n"
            "这个调度器会优先处理解码请求，只有在解码队列为空时才会安排新的预填充任务，"
            "因此长文本不会阻塞已经在生成的短请求。\n"
            "英文：\n"
        ),
    },
    {
        "category": "chat",
        "text": "请解释一下 Transformer 里的注意力机制是怎么工作的，尽量详细一些。\n",
    },
    {
        "category": "chat",
        "text": "给我讲一个关于程序员和咖啡的短故事。\n",
    },
]


def build_prompts(path: str | None):
    if not path:
        return PROMPTS
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert isinstance(data, list) and data, "prompts 文件必须是 [{\"category\":..,\"text\":..}, ...]"
    for item in data:
        assert "text" in item, f"缺少 text 字段: {item}"
    for item in data:
        item.setdefault("category", "custom")
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("/data/Qwen3-4B/"))
    ap.add_argument("--out", default="traces.jsonl")
    ap.add_argument("--prompts", default=None, help="自定义 prompt 的 json 文件")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--chat-template", action="store_true", help="用模型的 chat template 包一层")
    ap.add_argument("--no-thinking", action="store_true",
                    help="关闭 Qwen3 思考模式，直接出答案（测 copy 型负载时必须加）")
    ap.add_argument("--enforce-eager", action="store_true")
    args = ap.parse_args()

    # 这个仓库的 Sampler 是 logits / temperature，temperature=0 会除零，最小值给 1e-6
    temperature = max(args.temperature, 1e-6)

    prompts = build_prompts(args.prompts)
    llm = LLM(args.model, enforce_eager=args.enforce_eager, max_model_len=4096)
    tokenizer = llm.tokenizer

    def render(item_text: str) -> str:
        if not args.chat_template:
            return item_text
        messages = [{"role": "user", "content": item_text + (" /no_think" if args.no_thinking else "")}]
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=not args.no_thinking,
            )
        except TypeError:      # 老版本 tokenizer 不认 enable_thinking，退回 /no_think 软开关
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    texts = [render(item["text"]) for item in prompts]

    sp = SamplingParams(temperature=temperature, max_tokens=args.max_tokens, ignore_eos=True)
    outputs = llm.generate(texts, sp, use_tqdm=False)

    out_path = Path(args.out)
    records = []
    with out_path.open("w", encoding="utf-8") as f:
        for item, text, output in zip(prompts, texts, outputs):
            prompt_ids = tokenizer.encode(text)
            output_ids = output["token_ids"]
            record = {
                "category": item["category"],
                "prompt_token_ids": prompt_ids,
                "output_token_ids": output_ids,
                "output_text": output["text"],
                "temperature": temperature,
            }
            records.append(record)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\n写入 {out_path.resolve()}  （{len(records)} 条轨迹）")
    print(f"{'category':<10} {'prompt':>7} {'output':>7}")
    for r in records:
        print(f"{r['category']:<10} {len(r['prompt_token_ids']):>7} {len(r['output_token_ids']):>7}")
    print("\n下一步：python tools/ngram_probe.py " + str(out_path))


if __name__ == "__main__":
    main()
