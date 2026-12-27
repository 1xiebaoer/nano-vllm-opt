import torch, triton, triton.language as tl, itertools, gc

@triton.jit
def _w8a16(x_ptr,w_ptr,s_ptr,y_ptr,M,N,K,
           sxm,sxk,swn,swk,sym,syn,
           BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    pid_m=tl.program_id(0); pid_n=tl.program_id(1)
    offs_m=pid_m*BM+tl.arange(0,BM)
    offs_n=pid_n*BN+tl.arange(0,BN)
    offs_k=tl.arange(0,BK)
    acc=tl.zeros((BM,BN),dtype=tl.float32)
    for k0 in range(0,K,BK):
        kk=k0+offs_k
        x=tl.load(x_ptr+offs_m[:,None]*sxm+kk[None,:]*sxk,
                  mask=(offs_m[:,None]<M)&(kk[None,:]<K),other=0.0)
        w=tl.load(w_ptr+offs_n[:,None]*swn+kk[None,:]*swk,
                  mask=(offs_n[:,None]<N)&(kk[None,:]<K),other=0)
        sc=tl.load(s_ptr+offs_n,mask=offs_n<N,other=0.0)
        w=w.to(x.dtype)*sc.to(x.dtype)[:,None]
        acc+=tl.dot(x,tl.trans(w),out_dtype=tl.float32)
    tl.store(y_ptr+offs_m[:,None]*sym+offs_n[None,:]*syn,
             acc.to(y_ptr.dtype.element_ty),
             mask=(offs_m[:,None]<M)&(offs_n[None,:]<N))

def w8_mm(x,q,s,y,BM,BN,BK,warps,stages):
    N,K=q.shape; M=x.size(0)
    grid=(triton.cdiv(M,BM),triton.cdiv(N,BN))
    _w8a16[grid](x,q,s,y,M,N,K,x.stride(0),x.stride(1),
                 q.stride(0),q.stride(1),y.stride(0),y.stride(1),
                 BM=BM,BN=BN,BK=BK,num_warps=warps,num_stages=stages)

def quant(w):
    wf=w.float()
    step=(wf.abs().amax(1,keepdim=True).clamp_min(1e-8)/127.0)
    q=(wf/step).round().clamp(-127,127).to(torch.int8)
    return q, step.squeeze(1).to(torch.float16)

LAYERS=[("qkv",4608,2560),("o",2560,2560),("gate_up",19456,2560),("down",2560,9728)]
LM=("lm_head",151936,2560)
DT=torch.bfloat16

CFGS=[(128,64,64,8,3),(128,128,64,8,3),(128,128,128,8,4),
      (256,64,64,8,3),(256,64,64,8,4),(64,128,128,8,4),(128,64,128,8,4)]

torch.manual_seed(0)
W,Q,S,X,Y={},{},{},{},{}
for name,N,K in LAYERS+[LM]:
    w=torch.randn(N,K,device="cuda",dtype=DT)*0.02
    W[name]=w; Q[name],S[name]=quant(w)
    W[name+"_T"]=w.t()

SINK=torch.empty(128*1024*1024,dtype=torch.float32,device="cuda")

def alloc(M):
    for name,N,K in LAYERS+[LM]:
        X[name]=torch.randn(M,K,device="cuda",dtype=DT)
        Y[name]=torch.empty(M,N,device="cuda",dtype=DT)

def run_fp16():
    for _ in range(36):
        for name,_,_ in LAYERS:
            torch.mm(X[name],W[name+"_T"],out=Y[name])
    torch.mm(X["lm_head"],W["lm_head_T"],out=Y["lm_head"])

def run_int8(cfg):
    BM,BN,BK,wp,st=cfg
    for _ in range(36):
        for name,_,_ in LAYERS:
            w8_mm(X[name],Q[name],S[name],Y[name],BM,BN,BK,wp,st)
    w8_mm(X["lm_head"],Q["lm_head"],S["lm_head"],Y["lm_head"],BM,BN,BK,wp,st)

def make_graph(fn):
    fn(); torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g

def bench(g,iters=10):
    ts=[]
    for _ in range(iters):
        SINK.zero_(); torch.cuda.synchronize()
        st_,en_=torch.cuda.Event(True),torch.cuda.Event(True)
        st_.record(); g.replay(); en_.record(); torch.cuda.synchronize()
        ts.append(st_.elapsed_time(en_))
    ts.sort(); return ts[len(ts)//2]

for M in (256,1024):
    alloc(M)
    g=make_graph(run_fp16); t_fp=bench(g); del g; gc.collect(); torch.cuda.empty_cache()
    print(f"\n===== M={M}   fp16 {t_fp:.2f} ms/步 =====")
    best=(1e9,None)
    for cfg in CFGS:
        try:
            g=make_graph(lambda c=cfg: run_int8(c))
            t=bench(g)
            print(f"  cfg={cfg}  {t:7.2f} ms   {t_fp/t:5.3f}x")
            if t<best[0]: best=(t,cfg)
            del g; gc.collect(); torch.cuda.empty_cache()
        except Exception as e:
            print(f"  cfg={cfg}  失败: {str(e)[:60]}")
    print(f"  >>> 最优 {best[1]}  {best[0]:.2f} ms  {t_fp/best[0]:.3f}x")
