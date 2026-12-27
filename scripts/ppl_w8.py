import argparse, sys, os, torch
sys.path.insert(0, os.getcwd())
from nanovllm.config import Config
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.utils.loader import load_model
from nanovllm.utils.context import set_context, reset_context
from transformers import AutoTokenizer

import torch.distributed as dist
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29511")
dist.init_process_group("nccl", rank=0, world_size=1)

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="fp16", choices=["fp16", "w8"])
ap.add_argument("--tokens", type=int, default=2048)
ap.add_argument("--model", default="/data/Qwen3-4B/")
a = ap.parse_args()

torch.set_default_dtype(torch.bfloat16)
torch.set_default_device("cuda")

cfg = Config(a.model, max_model_len=4096)
hf = cfg.hf_config
head_dim = getattr(hf, "head_dim", hf.hidden_size // hf.num_attention_heads)

model = Qwen3ForCausalLM(hf)
load_model(model, a.model)
model.eval()

if a.mode == "w8":
    from nanovllm.layers.w8a16 import quantize_model
    n, freed = quantize_model(model)
    print(f"[W8] {n} layers, -{freed/1e9:.2f} GB")

# 临时 KV cache（PPL 只要几条序列的空间）
nb = 64
kv = torch.empty(2, hf.num_hidden_layers, nb, 256,
                 hf.num_key_value_heads, head_dim, dtype=torch.bfloat16)
i = 0
for m in model.modules():
    if hasattr(m, "k_cache") and hasattr(m, "v_cache"):
        m.k_cache = kv[0, i]
        m.v_cache = kv[1, i]
        i += 1
print("attached kv to", i, "layers")

tok = AutoTokenizer.from_pretrained(a.model)
TEXT = """注意力的计算过程可以分成三步。首先把输入映射成查询、键和值三个矩阵，
然后计算查询与所有键的相似度并归一化成权重，最后用这些权重对值做加权求和。整个过程
可以并行完成，这也是 Transformer 比循环神经网络训练更快的主要原因。

那天下午下着小雨，他撑着伞沿着河岸慢慢走。岸边的柳树被风吹得东倒西歪，几只麻雀躲在
屋檐下整理羽毛。走到桥头的时候，他忽然想起很多年前也是这样的天气，也是这条路，只是
那时候身边的人已经不再联系了。

报销流程分为四步：填写申请单、部门负责人签字、财务审核、银行转账。其中第二步必须在
出差结束后十个工作日内完成，逾期需要补充说明。如果金额超过五千元，还需要分管领导审批，
整个周期通常延长三个工作日。

很多人以为读书的目的是获取信息，其实更重要的是训练思考的方式。信息可以随时检索，但
判断信息真伪、把零散知识连成体系的能力，只能靠长期阅读慢慢养成。这也是为什么读经典
比读摘要更费时间，却更值得。

光在真空中的速度约为每秒三十万公里，这个数值在任何参考系下都不变。正是这个看似违反
直觉的假设，引出了时间膨胀和长度收缩的结论。卫星导航系统每天都要根据相对论修正时钟，
否则定位误差会以每天十公里左右的速度累积。

安装之前先确认显卡驱动版本，然后创建独立的虚拟环境，避免和系统自带的依赖冲突。装完
之后用一条简单命令验证，如果输出里有设备名称和显存容量，就说明配置成功。遇到权限
错误时不要直接加最高权限，先检查目录归属。"""

ids = tok(TEXT, return_tensors="pt").input_ids[0][:a.tokens].cuda()
L = ids.numel()

cu = torch.tensor([0, L], dtype=torch.int32)
slot = torch.arange(L, dtype=torch.int32)
set_context(True, cu, cu.clone(), L, L, slot, None, None)
with torch.inference_mode():
    hidden = model(ids, torch.arange(L))
reset_context()

if a.mode == "w8":
    from nanovllm.layers.w8a16 import w8a16_linear
    logits = w8a16_linear(hidden, model.lm_head.qweight, model.lm_head.scale)
else:
    logits = hidden @ model.lm_head.weight.data.T

logits = logits[:-1].float()
loss = torch.nn.functional.cross_entropy(logits, ids[1:])
print(f"{a.mode}: {L} tokens  loss={loss.item():.4f}  PPL={loss.exp().item():.4f}")
