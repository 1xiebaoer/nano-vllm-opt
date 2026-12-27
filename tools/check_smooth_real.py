import torch, sys
sys.path.insert(0, ".")
from tools.check_smooth import w8a8_ref, smooth_scale, rel_err

d = torch.load("act_sample.pt")
x = d["x"].cuda().bfloat16()
w = d["w"].cuda().bfloat16()
print(f"{d['name']}  x={tuple(x.shape)} w={tuple(w.shape)}")

ref = x.float() @ w.float().t()
e0 = rel_err(w8a8_ref(x, w), ref)

s = smooth_scale(x.float().abs().amax(0), w)
x_s = (x.float() * (1.0 / s)).bfloat16()
w_s = (w.float() * s.unsqueeze(0)).bfloat16()
e1 = rel_err(w8a8_ref(x_s, w_s), ref)

print(f"不平滑  {e0:.4f}")
print(f"SmoothQ {e1:.4f}")
print(f"改善    {e0/e1:.2f}x")