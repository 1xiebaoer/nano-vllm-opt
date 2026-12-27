import os, sys, torch
sys.path.insert(0, os.path.expanduser("~/nano-vllm/my-vllm"))
from nanovllm import LLM, SamplingParams
from tools.calibrate import PROMPTS

TARGET = "model.layers.16.mlp.down_proj"

def main():
    llm = LLM("/data/Qwen3-4B/", max_model_len=4096)
    model = llm.model_runner.model
    buf, saved = [], {}

    def hook(m, inp, out):
        if len(buf) < 8:
            buf.append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())

    mod = dict(model.named_modules())[TARGET]
    h = mod.register_forward_hook(hook)
    sp = SamplingParams(temperature=1e-6, max_tokens=8, ignore_eos=True)
    for p in PROMPTS[:8]:
        llm.generate([p], sp, use_tqdm=False)
    h.remove()

    x = torch.cat(buf, 0)[:2048]                    # [M, K]
    w = mod.weight.detach().float().cpu()            # [N, K] 真实权重
    torch.save({"x": x, "w": w, "name": TARGET}, "act_sample.pt")
    print(f"saved x={tuple(x.shape)} w={tuple(w.shape)}")

if __name__ == "__main__":
    main()