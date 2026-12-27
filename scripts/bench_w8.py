import torch, triton, triton.language as tl

@triton.jit
def _w8a16(x_ptr, w_ptr, s_ptr, y_ptr, M, N, K,
           sxm, sxk, swn, swk, sym, syn,
           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0); pid_n = tl.program_id(1)
    offs_m = pid_m*BM + tl.arange(0, BM)
    offs_n = pid_n*BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + offs_k
        w = tl.load(w_ptr + offs_n[:, None]*swn + kk[None, :]*swk,
                    mask=(offs_n[:, None] < N) & (kk[None, :] < K), other=0)
        sc = tl.load(s_ptr + offs_n, mask=offs_n < N, other=0.0)
        w = w.to(tl.float16) * sc[:, None]
        x = tl.load(x_ptr + offs_m[:, None]*sxm + kk[None, :]*sxk,
                    mask=(offs_m[:, None] < M) & (kk[None, :] < K), other=0.0)
        acc += tl.dot(x, tl.trans(w), out_dtype=tl.float32)
    tl.store(y_ptr + offs_m[:, None]*sym + offs_n[None, :]*syn,
             acc.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))

def w8_mm(x, q, s, y, BM=16, BN=64, BK=128, warps=4, stages=3):
    N, K = q.shape; M = x.size(0)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _w8a16[grid](x, q, s, y, M, N, K, x.stride(0), x.stride(1),
                 q.stride(0), q.stride(1), y.stride(0), y.stride(1),
                 BM=BM, BN=BN, BK=BK, num_warps=warps, num_stages=stages)

def quant(w):
    amax = w.abs().amax(1, keepdim=True).clamp_min(1e-8)
    sc = (amax/127).squeeze(1).half()
    return (w/amax*127).round().clamp_(-127,127).to(torch.int8), sc

M = 1
LAYERS = [("qkv",4608,2560),("o",2560,2560),("gate_up",19456,2560),("down",2560,9728)]
LM = ("lm_head",151936,2560)

torch.manual_seed(0)
W, Q, S, X, Y = {}, {}, {}, {}, {}
for name,N,K in LAYERS + [LM]:
    w = torch.randn(N,K,device="cuda",dtype=torch.float16)*0.02
    W[name] = w; Q[name], S[name] = quant(w)
    X[name] = torch.randn(M,K,device="cuda",dtype=torch.float16)
    Y[name] = torch.empty(M,N,device="cuda",dtype=torch.float16)
    W[name+"_T"] = w.t()

def run_fp16():
    for _ in range(36):
        for name,_,_ in LAYERS:
            torch.mm(X[name], W[name+"_T"], out=Y[name])
    torch.mm(X["lm_head"], W["lm_head_T"], out=Y["lm_head"])

def run_int8(cfg):
    for _ in range(36):
        for name,_,_ in LAYERS:
            w8_mm(X[name], Q[name], S[name], Y[name], *cfg)
    w8_mm(X["lm_head"], Q["lm_head"], S["lm_head"], Y["lm_head"], *cfg)

SINK = torch.empty(128*1024*1024, dtype=torch.float32, device="cuda")   # 512MB

def make_graph(fn):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g

def bench(g, iters=20):
    ts=[]
    for _ in range(iters):
        SINK.zero_(); torch.cuda.synchronize()
        st,en = torch.cuda.Event(True), torch.cuda.Event(True)
        st.record(); g.replay(); en.record(); torch.cuda.synchronize()
        ts.append(st.elapsed_time(en))
    ts.sort(); return ts[len(ts)//2]

print("编译/CUDA Graph 捕获中...")
g_fp = make_graph(run_fp16)
t_fp = bench(g_fp)

best = (1e9, None)
for cfg in [(16,64,128,4,3),(16,32,128,4,3),(16,64,64,4,3),(16,128,64,8,3)]:
    try:
        g = make_graph(lambda c=cfg: run_int8(c))
        t = bench(g, iters=10)
        print(f"  int8 cfg={cfg}: {t:.3f} ms/步")
        if t < best[0]: best = (t, cfg)
    except Exception as e:
        print(f"  cfg={cfg} 失败: {e}")

t8, cfg = best
print(f"\n{'='*56}")
print(f"fp16  step: {t_fp:6.3f} ms   （引擎实测约 9.95ms，用于对照）")
print(f"int8  step: {t8:6.3f} ms   cfg={cfg}")
print(f"GEMM 加速 : {t_fp/t8:6.2f}x")
print(f"含其它 0.85ms 的整步: {t_fp+0.85:.2f} → {t8+0.85:.2f} ms  ≈ {(t_fp+0.85)/(t8+0.85):.2f}x")
