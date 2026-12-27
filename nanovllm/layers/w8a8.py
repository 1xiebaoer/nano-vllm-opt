import torch
import triton
import triton.language as tl

_CFG_SMALL = (16, 64, 128)      # M <= 64   （decode / 投机）
_CFG_BIG   = (64, 128, 128)     # M >  64   （prefill / 高并发）


def _pick_cfg(M):
    return _CFG_SMALL if M <= 64 else _CFG_BIG
# 量化的kernel,用于int8 gemm
@triton.jit
def _w8a8_kernel(a_ptr,b_ptr,sa_ptr,sb_ptr,y_ptr,
                 M,N,K,
                 sam,sak,sbk,sbn,sym,syn,
                 BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    pid_m=tl.program_id(0)
    pid_n=tl.program_id(1)
    offs_m=pid_m*BM+tl.arange(0,BM)
    offs_n=pid_n*BN+tl.arange(0,BN)
    offs_k=tl.arange(0,BK)

    acc=tl.zeros((BM,BN),dtype=tl.int32)

    for k0 in range(0,K,BK):
        kk=k0+offs_k
        #激活：[M,K]
        a=tl.load(a_ptr+offs_m[:,None]*sam+kk[None,:]*sak,
                  mask=(offs_m[:,None]<M) & (kk[None,:]<K),other=0)
        # 权重：【K，N】
        b=tl.load(b_ptr+kk[:,None]*sbk+offs_n[None,:]*sbn,
                  mask=(kk[:,None]<K) & (offs_n[None,:]<N),other=0)
        acc+=tl.dot(a,b,out_dtype=tl.int32)

    as_=tl.load(sa_ptr+offs_m,mask=offs_m<M,other=0.0)
    bs_=tl.load(sb_ptr+offs_n,mask=offs_n<N,other=0.0)
    y=acc.to(tl.float32)*(as_[:,None]*bs_[None,:])
    tl.store(y_ptr+offs_m[:,None]*sym+offs_n[None,:]*syn,
             y.to(y_ptr.dtype.element_ty),
             mask=(offs_m[:,None]<M) & (offs_n[None,:]<N))

# 激活的量化kernel,两躺扫描融合多个算子
@triton.jit
def _quant_row_kernel(x_ptr,q_ptr,s_ptr,invs_ptr,M,K,sxm,sxk,sqm,sqk,BK:tl.constexpr,HAS_INVS:tl.constexpr):
    row=tl.program_id(0)
    x_row=x_ptr+row*sxm
    q_row=q_ptr+row*sqm
    offs=tl.arange(0,BK)
    amax=0.0
    # 第一行：求每一行的max,对应xf=x.detach().float()
    #     step=(xf.abs().amax(dim=-1,keepdim=True).clamp_min(1e-8)/127.0)
    for k0 in range(0,K,BK):
        kk=k0+offs
        v=tl.load(x_row+kk*sxk,mask=kk<K,other=0.0).to(tl.float32)
        if HAS_INVS:
            v=v*tl.load(invs_ptr+kk,mask=kk<K,other=1.0).to(tl.float32)
        amax=tl.maximum(amax,tl.max(tl.abs(v)))

    scale=tl.maximum(amax,1e-8)/127.0
#     第二躺：量化
    for k0 in range(0,K,BK):
        kk=k0+offs
        # 取x
        v=tl.load(x_row+kk*sxk,mask=kk<K,other=0.0).to(tl.float32)
        if HAS_INVS:
            v=v*tl.load(invs_ptr+kk,mask=kk<K,other=1.0).to(tl.float32)
        r=tl.fdiv(v,scale,ieee_rounding=True)
        # 量化
        q=tl.floor(r+0.5)
        q=tl.maximum(tl.minimum(q,127.0),-127.0)
        tl.store(q_row+kk*sqk,q.to(tl.int8),mask=kk<K)
    tl.store(s_ptr+row,scale)

#运行时激活的量化过程
def quant_act_fast(x,inv_s=None):
    K=x.shape[-1]
    x2=x.reshape(-1,K)
    M=x2.size(0)
    if not x2.is_contiguous():
        x2=x2.contiguous()
    q=torch.empty((M,K),dtype=torch.int8,device=x.device)
    s=torch.empty((M,),dtype=torch.float32,device=x.device)
    invs = inv_s if inv_s is not None else s
    BS=1024
    _quant_row_kernel[(M,)](x2,q,s,invs,M,K,
                            x2.stride(0),x2.stride(1),

                            q.stride(0),q.stride(1),
                            BK=BS,HAS_INVS=(inv_s is not None),num_warps=4)
    return q,s




# 权重离线扫描并量化
def prep_weight(w):
    """w: [N,K] fp16  ->  b: [K,N] int8 (转置, contiguous), scale: [N] fp16"""
    wf=w.detach().float()
    step=(wf.abs().amax(dim=1,keepdim=True).clamp_min(1e-8)/127.0)
    q=(wf/step).round().clamp(-127,127).to(torch.int8)
    return q.t().contiguous(),step.squeeze(1).to(torch.float16)

def quant_act(x):
    """per-token 对称量化（实验版，用 torch 算子，后面可以换成 kernel）"""
    xf=x.detach().float()
    step=(xf.abs().amax(dim=-1,keepdim=True).clamp_min(1e-8)/127.0)
    q=(xf/step).round().clamp(-127,127).to(torch.int8)
    return q,step.squeeze(1)

def w8a8_linear(x,b,w_scale,inv_s=None,cfg=None,):
    K,N=b.shape
    shape=x.shape
    x2=x.reshape(-1,K)
    M=x2.size(0)
    if cfg is None:
        cfg=_pick_cfg(M)
    a,a_scale=quant_act_fast(x2,inv_s)
    y=torch.empty((M,N),dtype=x.dtype,device=x.device)
    BM,BN,BK=cfg
    grid=(triton.cdiv(M,BM),triton.cdiv(N,BN))
    _w8a8_kernel[grid](a,b,a_scale,w_scale,y,M,N,K,
                       a.stride(0),a.stride(1),
                       b.stride(0),b.stride(1),
                       y.stride(0),y.stride(1),
                       BM=BM,BN=BN,BK=BK,num_warps=8,num_stages=3)
    return y.view(*shape[:-1],N)


