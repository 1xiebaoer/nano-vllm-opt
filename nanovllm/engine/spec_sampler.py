"""投机采样的接受 / 拒绝逻辑。

N-gram 的草稿是"点质量"分布，所以标准投机采样退化成：
    以 p(草稿 token) 的概率接受
    拒绝时：从残差分布采样 —— 把 p 里被拒的那个 token 概率置 0，再归一化
    全接受时：用第 k+1 个位置的分布补一个 bonus token

同步优化（每条 1.4ms 的主要来源）：
1. greedy 判断从 GPU 张量改成主机侧布尔参数（原来 bool(...all()) 每步一次同步）
2. 原来有 if rejected.any(): —— 这也是一次 D2H 同步，改成张量掩码
3. 原来每条序列 int(first_rej[b]) + 两次 .tolist()，改成整批一次回读
"""

import torch


def _pack_tokens(draft, first_rej, bonus, K, dev):
    """把 (接受前缀 + bonus) 拼成 [B, K+1]（无效位 -1），只回读一次。"""
    B = draft.size(0)
    idx = torch.arange(K + 1, device=dev).unsqueeze(0)              # [1, K+1]
    dpad = torch.full((B, K + 1), -1, dtype=torch.long, device=dev)
    dpad[:, :K] = draft
    packed = torch.where(idx < first_rej.unsqueeze(1), dpad, bonus.unsqueeze(1))
    acc = first_rej.tolist()        # 同步 1：整批一起读
    rows = packed.tolist()          # 同步 2：紧跟其后，基本不额外等待
    return [r[:n + 1] for r, n in zip(rows, acc)]


@torch.no_grad()
def spec_sample(logits, draft, temperatures, greedy: bool = False):
    """
        logits       : [B, k+1, V]
        draft        : [B, k]      无效位置填 -1
        temperatures : [B]
        greedy       : 由主机侧传入（温度已知，不要问 GPU）
    """
    B, K1, V = logits.shape
    K = K1 - 1
    dev = logits.device

    p = torch.softmax(logits.float() / temperatures.view(B, 1, 1), dim=-1)

    # ---------- 贪心路径 ----------
    if greedy:
        arg = p.argmax(dim=-1)                                  # [B, K+1]
        if K == 0:
            return ([[int(t)] for t in arg[:, 0]],
                    torch.zeros(B, dtype=torch.long, device=dev))
        valid = draft >= 0
        hit = (draft == arg[:, :K]) & valid
        first_rej = torch.where(hit.all(dim=1),
                                torch.full((B,), K, dtype=torch.long, device=dev),
                                (~hit).long().argmax(dim=1))
        bonus = arg.gather(1, first_rej.unsqueeze(1)).squeeze(1)
        return _pack_tokens(draft, first_rej, bonus, K, dev), first_rej

    if K == 0:                                                  # 没有草稿
        bonus = torch.multinomial(p[:, 0], 1).squeeze(-1)
        return [[int(t)] for t in bonus], torch.zeros(B, dtype=torch.long, device=dev)

    # ---------- 1. 逐位判定 ----------
    valid = draft >= 0
    p_draft = p[:, :K].gather(2, draft.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    p_draft = torch.where(valid, p_draft, torch.zeros_like(p_draft))
    u = torch.rand_like(p_draft)
    acc = u < p_draft
    first_rej = torch.where(acc.all(dim=1),
                            torch.full((B,), K, dtype=torch.long, device=dev),
                            (~acc).long().argmax(dim=1))

    # ---------- 2. 选分布：拒绝用残差，全接受用最后一位 ----------
    rows = torch.arange(B, device=dev)
    p_sel = p[rows, first_rej.clamp(max=K)]                     # 高级索引，已是拷贝
    j = first_rej.clamp(max=K - 1)
    d = draft.gather(1, j.unsqueeze(1)).squeeze(1)              # 被拒位置的草稿 token
    do_zero = (first_rej < K) & (d >= 0)                        # 掩码，不用 if
    p_sel[rows[do_zero], d[do_zero]] = 0.0
    p_sel = p_sel / p_sel.sum(-1, keepdim=True).clamp_min(1e-20)
    bonus = torch.multinomial(p_sel, 1).squeeze(-1)

    return _pack_tokens(draft, first_rej, bonus, K, dev), first_rej