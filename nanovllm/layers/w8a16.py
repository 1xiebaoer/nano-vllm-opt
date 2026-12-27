import os
import types
import gc
import torch
import triton
import triton.language as tl
from torch import nn
from nanovllm.layers.w8a8 import w8a8_linear
from nanovllm.utils.context import get_context

# (BM, BN, BK, num_warps, num_stages)，按 M 分档；由 triton-quant-gemm 扫描得出
_CFG_TINY  = (16, 32, 128, 4, 4)     # M <= 16
_CFG_SMALL = (16, 64, 128, 4, 3)     # 16 < M <= 64
_CFG_MID   = (32, 64, 64, 4, 3)      # 64 < M <= 256
_CFG_LARGE = (128, 64, 64, 8, 3)     # M > 256

_FORCE_CFG = None                    # 非 None 时强制覆盖（bench 用）
_STAGES    = None                    # 非 None 时覆盖 num_stages（bench 用）

_W8_LMHEAD   = os.getenv("NANOVLLM_W8_LMHEAD", "1") == "1"

_SMOOTH = os.getenv("NANOVLLM_SMOOTH", "")          # 校准文件路径；空=不平滑
_ALPHA  = float(os.getenv("NANOVLLM_SMOOTH_ALPHA", "0.5"))

def _smooth_scale(ax,w,alpha=_ALPHA):
    """ax:[K] 激活每通道峰值, w:[N,K] → S:[K]"""
    ax=ax.float().clamp_min(1e-5)
    aw=w.detach().float().abs().amax(dim=0).clamp_min(1e-5)

    return (ax.pow(alpha)/aw.pow(1-alpha)).clamp(1e-2,1e2)

def _pick_cfg(M):
    if _FORCE_CFG is not None:
        c = tuple(_FORCE_CFG)
    elif M <= 16:
        c = _CFG_TINY
    elif M <= 64:
        c = _CFG_SMALL
    elif M <= 256:
        c = _CFG_MID
    else:
        c = _CFG_LARGE

    if len(c) == 4:
        c = c + (3,)
    if _STAGES is not None:
        c = c[:4] + (_STAGES,)
    return c


@triton.jit
def _w8a16_kernel(x_ptr,w_ptr,s_ptr,y_ptr,M,N,K,
                  sxm,sxk,swn,swk,sym,syn,
                  BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    pid_m=tl.program_id(0)
    pid_n=tl.program_id(1)

    offs_m=pid_m*BM+tl.arange(0,BM)
    offs_n=pid_n*BN+tl.arange(0,BN)
    offs_k=tl.arange(0,BK)

    acc=tl.zeros((BM,BN),dtype=tl.float32)
    for k0 in range(0,K,BK):
        kk=k0+offs_k
        x = tl.load(x_ptr + offs_m[:, None] * sxm + kk[None, :] * sxk,
                    mask=(offs_m[:, None] < M) & (kk[None, :] < K), other=0.0)
        w=tl.load(w_ptr+offs_n[:,None]*swn+kk[None,:]*swk,
                  mask=(offs_n[:,None]<N) & (kk[None,:]<K),other=0)
        sc=tl.load(s_ptr+offs_n,mask=offs_n<N,other=0.0)
        w=w.to(x.dtype)*sc.to(x.dtype)[:,None]              # 反量化只在寄存器里

        acc+=tl.dot(x,tl.trans(w),out_dtype=tl.float32)
    tl.store(y_ptr+offs_m[:,None]*sym+offs_n[None,:]*syn,
             acc.to(y_ptr.dtype.element_ty),
             mask=(offs_m[:,None]<M) & (offs_n[None,:]<N))


def w8a16_linear(x:torch.Tensor,qweight:torch.Tensor,scale:torch.Tensor):
    N,K=qweight.shape
    shape=x.shape
    x2=x.reshape(-1,K)
    if not x2.is_contiguous():
        x2=x2.contiguous()
    M=x2.size(0)
    BM,BN,BK,warps,stages=_pick_cfg(M)

    y=torch.empty((M,N),dtype=x.dtype,device=x.device)
    grid=(triton.cdiv(M,BM),triton.cdiv(N,BN))
    _w8a16_kernel[grid](x2,qweight,scale,y,M,N,K,
                        x2.stride(0),x2.stride(1),
                        qweight.stride(0),qweight.stride(1),
                        y.stride(0),y.stride(1),
                        BM=BM,BN=BN,BK=BK,num_warps=warps,num_stages=stages)
    return y.view(*shape[:-1],N)


def quantize_weight(w:torch.Tensor):
    """w:[N,K] -> q:int8[N,K], scale:fp16[N]"""
    wf=w.detach().float()
    step=(wf.abs().amax(dim=1,keepdim=True).clamp_min(1e-8)/127.0)
    q=(wf/step).round().clamp(-127,127).to(torch.int8)
    scale=step.squeeze(1).to(torch.float16)
    return q.t().contiguous(),scale


class QuantLinear(nn.Module):
    def __init__(self,qweight:torch.Tensor,scale:torch.Tensor,inv_s:torch.Tensor=None):
        super().__init__()
        self.register_buffer("qweight",qweight)
        self.register_buffer("scale",scale)
        self.register_buffer("inv_s",inv_s)          # None 或 [K] fp32

    @classmethod
    def from_linear(cls,lin:nn.Module):
        q,s=quantize_weight(lin.weight.data)
        return cls(q,s)

    def forward(self,x):
        return w8a8_linear(x,self.qweight,self.scale,inv_s=self.inv_s)

    def extra_repr(self):
        N,K=self.qweight.shape
        return f"in_features={K}, out_features={N}, int8(per-channel)"

def quantize_model(model:nn.Module,lm_head=None):
    from nanovllm.layers.linear import LinearBase

    if lm_head is None:
        lm_head=_W8_LMHEAD

    # ══ ① 读校准统计，算每层的 S ═══════════════════════════════
    stats = torch.load(_SMOOTH, map_location="cpu", weights_only=False) if _SMOOTH else {}
    if stats:
        print(f"[Smooth] 载入 {len(stats)} 层统计，alpha={_ALPHA}")

    smap = {}
    for name,mod in model.named_modules():
        if isinstance(mod,LinearBase) and name in stats:
            smap[name] = _smooth_scale(stats[name].to(mod.weight.device), mod.weight.data)

    # ══ ② 能折进前置 Norm 的，改 γ 并【只记标记，不删 S】═════════
    FOLD = {
        ".self_attn.qkv_proj": ".input_layernorm",
        ".mlp.gate_up_proj":   ".post_attention_layernorm",
    }
    folded = set()
    for k in smap:
        for proj, norm_suffix in FOLD.items():
            if not k.endswith(proj):
                continue
            norm_name = k[: -len(proj)] + norm_suffix
            try:
                norm = model.get_submodule(norm_name)
            except AttributeError:
                print(f"[Smooth] 找不到 {norm_name}，改为走 kernel 缩放")
                continue
            norm.weight.data.div_(smap[k].to(norm.weight.dtype))
            folded.add(k)
            break

    # ══ ③ 权重乘 S → 量化 → 替换（S 一律乘，inv_s 只给没折叠的）══
    n,freed,kept = 0,0,0
    for name,mod in list(model.named_modules()):
        if not isinstance(mod,LinearBase):
            continue
        parent_name,_,child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model

        w = mod.weight.data
        inv_s = None
        s = smap.get(name)
        if s is not None:
            w = w.float() * s.unsqueeze(0)                 # ← 无条件乘 S
            if name not in folded:
                inv_s = (1.0/s).float().contiguous()       # ← 只有 o_proj/down_proj
                kept += 1

        q,sc = quantize_weight(w)
        new = QuantLinear(q,sc,inv_s)
        freed += mod.weight.numel()*2 - new.qweight.numel()
        setattr(parent,child,new)
        n += 1

    if stats:
        print(f"[Smooth] 折叠进 Norm {len(folded)} 层，走 kernel 缩放 {kept} 层")

    if lm_head:
        _quantize_lm_head(model)
    gc.collect()
    torch.cuda.empty_cache()
    return n,freed


def _quantize_lm_head(model:nn.Module):
    """lm_head 保留 prefill 的 gather 逻辑，只把线性部分换成量化版。"""
    head=getattr(model,"lm_head",None)
    if head is None or not hasattr(head,"weight"):
        return
    if getattr(head,"tp_size",1)>1:
        return

    q,s=quantize_weight(head.weight.data)
    head.register_buffer("qweight",q)
    head.register_buffer("scale",s)

    def _forward(self,x):
        ctx=get_context()
        if ctx.is_prefill:
            x=x[ctx.cu_seqlens_q[1:]-1].contiguous()
        return w8a8_linear(x,self.qweight,self.scale)

    head.forward=types.MethodType(_forward,head)
    try:
        del head.weight
    except Exception:
        pass