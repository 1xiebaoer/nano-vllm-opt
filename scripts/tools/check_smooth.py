import os, sys, torch
sys.path.insert(0, os.path.expanduser("~/nano-vllm/my-vllm"))

torch.manual_seed(0)
DEV = "cuda"


def quant_rtn(w, per_channel=True):
    """w: [N,K] -> int8 [N,K], scale [N]（per-output-channel RTN）"""
    wf = w.float()
    if per_channel:
        step = wf.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
    else:
        step = wf.abs().amax().clamp_min(1e-8) / 127.0
    q = (wf / step).round().clamp(-127, 127).to(torch.int8)
    return q, step.squeeze(-1) if per_channel else step


def quant_act_token(x):
    """x: [M,K] -> int8 [M,K], scale [M]（per-token 动态）"""
    xf = x.float()
    step = xf.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
    q = (xf / step).round().clamp(-127, 127).to(torch.int8)
    return q, step.squeeze(1)


def w8a8_ref(x, w):
    """纯 PyTorch 的 W8A8（per-channel 权重 + per-token 激活），不含平滑"""
    qw, sw = quant_rtn(w)                       # [N,K], [N]
    qa, sa = quant_act_token(x)                 # [M,K], [M]
    acc = qa.float() @ qw.float().t()           # [M,N] 用 fp32 模拟 int32 累加
    return acc * sa[:, None] * sw[None, :]


def smooth_scale(ax, w, alpha=0.5):
    """ax: [K] 激活每通道峰值; w: [N,K] -> S: [K]"""
    ax = ax.float().clamp_min(1e-5)
    aw = w.float().abs().amax(dim=0).clamp_min(1e-5)
    return (ax.pow(alpha) / aw.pow(1 - alpha)).clamp(1e-2, 1e2)


def rel_err(y, ref):
    return ((y - ref).abs().max() / ref.abs().max()).item()


def main():
    N, K, M = 4096, 2560, 256
    w = torch.randn(N, K, dtype=torch.bfloat16, device=DEV)

    # 造三种激活分布，看平滑在哪种下有用
    cases = {
        "正态（无离群）":    torch.randn(M, K, device=DEV),
        "轻度通道离群 10x": (torch.randn(M, K, device=DEV) *
                             (1 + 9 * (torch.rand(K, device=DEV) < 0.05))),
        "重度通道离群 100x": (torch.randn(M, K, device=DEV) *
                             (1 + 99 * (torch.rand(K, device=DEV) < 0.02))),
    }

    print(f"{'激活分布':<20} {'不平滑':>10} {'平滑':>10} {'改善':>8}  {'S 范围':>18}")
    print("-" * 72)

    for tag, x in cases.items():
        x = x.bfloat16()
        ref = x.float() @ w.float().t()

        # ---- 不平滑 ----
        y0 = w8a8_ref(x, w)
        e0 = rel_err(y0, ref)

        # ---- 平滑 ----
        s = smooth_scale(x.float().abs().amax(0), w)          # [K]
        w_s = (w.float() * s.unsqueeze(0)).bfloat16()          # W·diag(S)
        inv_s = (1.0 / s).float()                              # [K]

        # 激活先乘 S⁻¹，再走同样的 per-token 量化
        x_s = (x.float() * inv_s).bfloat16()
        y1 = w8a8_ref(x_s, w_s)
        e1 = rel_err(y1, ref)

        print(f"{tag:<20} {e0:>9.4f} {e1:>9.4f} {e0/max(e1,1e-9):>7.2f}x  "
              f"[{float(s.min()):.3f}, {float(s.max()):.3f}]")


if __name__ == "__main__":
    main()