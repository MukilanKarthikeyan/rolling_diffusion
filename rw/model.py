"""Diffusion-forcing transformer over interleaved (aL, aR, z) transition tokens.

Window of W = C + H steps starting at step t-C:
    z_0, then for i in 0..W-1: aL_i, aR_i, z_{i+1}
Every token carries its own discrete noise level k in {0..K} (0 = clean, K = pure noise) on the
linear path x_k = (1 - k/K) x0 + (k/K) eps. The noise level is the only conditioning path
(additive embedding); attention is bidirectional. The network predicts x0 for every token.
`zmask` removes z tokens from the sequence (action-only model: no future z tokens).
"""
import math
import torch
import torch.nn as nn


class DFModel(nn.Module):
    def __init__(self, sd, ad, na=2, C=4, H=16, K=16, d=256, L=6, nh=4, shift=1.0):
        super().__init__()
        self.cfg = dict(sd=sd, ad=ad, na=na, C=C, H=H, K=K, d=d, L=L, nh=nh, shift=shift)
        self.shift = shift
        self.sd, self.ad, self.na, self.C, self.H, self.K, self.W = sd, ad, na, C, H, K, C + H
        W = self.W
        self.zin = nn.Linear(sd, d)
        self.ain = nn.ModuleList([nn.Linear(ad, d) for _ in range(na)])
        self.typ = nn.Parameter(torch.randn(1 + na, d) * 0.02)
        self.pos = nn.Parameter(torch.randn(W + 1, d) * 0.02)
        self.lvl = nn.Embedding(K + 1, d)
        layer = nn.TransformerEncoderLayer(d, nh, 4 * d, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, L, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.zout = nn.Linear(d, sd)
        self.aout = nn.ModuleList([nn.Linear(d, ad) for _ in range(na)])

    def forward(self, A, Z, kA, kZ, zmask=None):
        """A [B,W,na,ad], Z [B,W+1,sd], kA [B,W,na], kZ [B,W+1] (long), zmask [B,W+1] bool (True = present)."""
        W = self.W
        hz = self.zin(Z) + self.typ[0] + self.pos + self.lvl(kZ)
        ha = [self.ain[m](A[:, :, m]) + self.typ[1 + m] + self.pos[:W] + self.lvl(kA[:, :, m]) for m in range(self.na)]
        x = torch.cat([hz] + ha, 1)
        pad = None
        if zmask is not None:
            pad = torch.cat([~zmask, torch.zeros(A.shape[0], self.na * W, dtype=torch.bool, device=A.device)], 1)
        x = self.norm(self.enc(x, src_key_padding_mask=pad))
        Zh = self.zout(x[:, :W + 1])
        Ah = torch.stack([self.aout[m](x[:, W + 1 + m * W:W + 1 + (m + 1) * W]) for m in range(self.na)], 2)
        return Ah, Zh


def lvl2s(k, K, shift=1.0):
    """Noise fraction s of level k. shift > 1 moves levels toward high noise (a log-SNR shift of
    -2 ln(shift)): s = shift*u / (1 + (shift-1)*u), u = k/K. s(0) = 0 and s(K) = 1 always."""
    u = k.float() / K
    return (shift * u / (1 + (shift - 1) * u))[..., None]


def add_noise(x0, k, K, eps=None, shift=1.0):
    """Noise x0 to per-token level k (k broadcastable to x0.shape[:-1])."""
    s = lvl2s(k, K, shift)
    eps = torch.randn_like(x0) if eps is None else eps
    return (1 - s) * x0 + s * eps


def ddim(x, x0h, k, k2, K, shift=1.0, eta=0.0):
    """Move x from level k to level k2 <= k given the x0 prediction (deterministic for eta = 0;
    eta > 0 replaces that share of the implied noise with fresh noise)."""
    s, s2 = lvl2s(k, K, shift), lvl2s(k2, K, shift)
    eps = (x - (1 - s) * x0h) / s.clamp(min=1e-6)
    if eta > 0:
        eps = (1 - eta ** 2) ** 0.5 * eps + eta * torch.randn_like(eps)
    out = (1 - s2) * x0h + s2 * eps
    return torch.where(s > 0, out, x)


def renoise(x, k, k2, K, shift=1.0):
    """Forward-noise x from level k to level k2 >= k."""
    s, s2 = lvl2s(k, K, shift), lvl2s(k2, K, shift)
    r = (1 - s2) / (1 - s).clamp(min=1e-6)
    var = (s2 ** 2 - (r * s) ** 2).clamp(min=0)
    out = r * x + var.sqrt() * torch.randn_like(x)
    return torch.where(s >= 1, x, out)


def wedge_levels(H, K, gamma=1.0, device="cpu"):
    """Level of the token at lag j (before the network call): round(K ((j+1)/H)^gamma)."""
    j = torch.arange(H, device=device).float()
    return (K * ((j + 1) / H) ** gamma).round().long().clamp(0, K)


def sample_levels(B, C, H, K, dev, na=2):
    """Training mixture of noise patterns. Returns kA [B,W,na], kZ [B,W+1]. Token types: na arms, then z."""
    nt = na + 1
    R = lambda *s: torch.rand(*s, device=dev)
    RI = lambda lo, hi, *s: torch.randint(lo, hi, s, device=dev)
    j = torch.arange(H, device=dev).float()
    mode = torch.multinomial(torch.tensor([0.30, 0.35, 0.20, 0.15], device=dev), B, True)
    # 0: independent per token
    f0 = RI(0, K + 1, B, nt, H)
    # 1: wedge family: clip(round(K((j+1)/H)^gamma) + delta, floor, K); covers warm-up and re-noised wedges
    gamma = torch.exp(math.log(0.4) + R(B, nt) * (math.log(2.5) - math.log(0.4)))
    gamma = torch.where(R(B, 1) < 0.5, gamma[:, :1].expand(B, nt), gamma)
    delta = torch.where(R(B, nt) < 0.5, 0, RI(1, K + 1, B, nt))
    delta = torch.where(R(B, 1) < 0.7, delta[:, :1].expand(B, nt), delta)
    floor = torch.where(R(B, 1) < 0.6, 0, RI(1, K + 1, B, 1))
    f1 = (K * ((j + 1) / H) ** gamma[..., None]).round().long() + delta[..., None]
    f1 = torch.maximum(f1, floor[..., None]).clamp(max=K)
    # 2: synchronized (chunked): actions share one level; z same / masked / clean / other level
    k = RI(1, K + 1, B, 1)
    zc = torch.multinomial(torch.tensor([0.4, 0.2, 0.2, 0.2], device=dev), B, True)[:, None]
    kz = torch.where(zc == 0, k, torch.where(zc == 1, K, torch.where(zc == 2, 0, RI(0, K + 1, B, 1))))
    f2 = torch.stack([k] * na + [kz], 1).expand(B, nt, H)
    # 3: one independent level per token type (UWM-style slices)
    f3 = RI(0, K + 1, B, nt, 1).expand(B, nt, H)
    m = mode[:, None, None]
    f = torch.where(m == 0, f0, torch.where(m == 1, f1, torch.where(m == 2, f2, f3)))
    # context: observed z mostly clean; past actions clean / masked (delusion fix) / random
    cz = torch.where(R(B, 1) < 0.9, 0, RI(0, K + 1, B, C + 1))
    u = R(B, 1, 1)
    ca = torch.where(u < 0.5, 0, torch.where(u < 0.8, K, RI(0, K + 1, B, C, na)))
    kA = torch.cat([ca.expand(B, C, na), f[:, :na].permute(0, 2, 1)], 1)
    kZ = torch.cat([cz.expand(B, C + 1), f[:, na]], 1)
    return kA, kZ


class Norm:
    def __init__(self, Z, A):
        self.zm, self.zs = Z.mean((0, 1)), Z.std((0, 1)).clamp(min=1e-3)
        self.am, self.as_ = A.mean((0, 1, 2)), A.std((0, 1, 2)).clamp(min=1e-3)

    def z(self, z): return (z - self.zm) / self.zs
    def a(self, a): return (a - self.am) / self.as_
    def ua(self, a): return a * self.as_ + self.am
    def uz(self, z): return z * self.zs + self.zm
    def state(self): return dict(zm=self.zm, zs=self.zs, am=self.am, as_=self.as_)

    @classmethod
    def load(cls, d):
        n = cls.__new__(cls)
        n.__dict__.update(d)
        return n


def train(Z, A, joint=True, steps=20000, bs=256, lr=3e-4, seed=0, log=None, C=4, H=16, K=16, **mk):
    """Z [N,T+1,sd], A [N,T,2,ad] raw demos. Pads C rest steps in front and H hold steps at the end."""
    dev = Z.device
    torch.manual_seed(seed)
    norm = Norm(Z, A)
    N, T = A.shape[:2]
    W, na = C + H, A.shape[2]
    Zn, An = norm.z(Z), norm.a(A)
    rest = norm.a(torch.zeros(A.shape[-1], device=dev)).expand(N, 1, na, -1)
    Zp = torch.cat([Zn[:, :1].expand(N, C, -1), Zn, Zn[:, -1:].expand(N, H, -1)], 1)
    Ap = torch.cat([rest.expand(N, C, na, -1), An, rest.expand(N, H, na, -1)], 1)
    model = DFModel(Z.shape[-1], A.shape[-1], na, C, H, K, **mk).to(dev)
    ema = DFModel(Z.shape[-1], A.shape[-1], na, C, H, K, **mk).to(dev)
    ema.load_state_dict(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=dev != 'cpu')
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.03)
    idx = torch.arange(W + 1, device=dev)
    zmask = None
    if not joint:
        zmask = (idx <= C)[None].expand(bs, -1)
    for it in range(steps):
        n = torch.randint(0, N, (bs,), device=dev)
        s = torch.randint(0, T, (bs,), device=dev)  # window start (padded index) = current step t
        Zw = Zp[n[:, None], s[:, None] + idx]
        Aw = Ap[n[:, None], s[:, None] + idx[:W]]
        kA, kZ = sample_levels(bs, C, H, K, dev, na)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev != "cpu"):
            Ah, Zh = model(add_noise(Aw, kA, K, shift=model.shift), add_noise(Zw, kZ, K, shift=model.shift), kA, kZ, zmask)
        Ah, Zh = Ah.float(), Zh.float()
        wa = (kA > 0).float()[..., None]
        wz = (kZ > 0).float()[..., None]
        if zmask is not None:
            wz = wz * zmask[..., None]
        la = ((Ah - Aw) ** 2 * wa).sum() / (wa.sum().clamp(min=1) * Aw.shape[-1])
        lz = ((Zh - Zw) ** 2 * wz).sum() / (wz.sum().clamp(min=1) * Zw.shape[-1])
        loss = la + lz
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            dec = min(0.999, (1 + it) / (10 + it))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - dec)
        if log and (it % 1000 == 0 or it == steps - 1):
            log(f"it {it:6d} la {la.item():.4f} lz {lz.item():.4f}")
    return ema.eval(), norm
