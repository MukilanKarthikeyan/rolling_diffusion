"""Closed-loop controllers built on one DFModel: rolling wedge (1 NFE/step) and chunked sampling.

All controllers work in normalized space; `rollout` handles (un)normalization.
Buffers at time t (before the call): A [B,H,2,ad] = a_t..a_{t+H-1}, Z [B,H,sd] = z_{t+1}..z_{t+H},
history hz [B,C+1,sd] = z_{t-C}..z_t (pinned clean), ha [B,C,2,ad] = executed a_{t-C}..a_{t-1}.
"""
import torch
from .model import ddim, renoise, wedge_levels


class _Base:
    def __init__(self, model, B, joint=True, mask_past=False, z_mode="co", eta=0.0):
        self.m, self.B, self.joint = model, B, joint
        self.mask_past, self.z_mode, self.eta, self.shift = mask_past, z_mode, eta, model.shift
        self.C, self.H, self.K = model.C, model.H, model.K
        self.dev = next(model.parameters()).device
        self.nfe = 0
        self.amp = self.dev.type == 'cuda'
        idx = torch.arange(model.W + 1, device=self.dev)
        self.zmask = None if joint else (idx <= self.C)[None].expand(B, -1)

    def _hist_reset(self, zn, rest_a):
        B, C, H, K = self.B, self.C, self.H, self.K
        self.hz = zn[:, None].repeat(1, C + 1, 1)
        self.ha = rest_a.expand(B, C, self.m.na, -1).clone()
        self.A = torch.randn(B, H, self.m.na, self.m.ad, device=self.dev)
        self.Z = torch.randn(B, H, self.m.sd, device=self.dev)
        self.kA = torch.full((B, H, self.m.na), K, device=self.dev)
        self.kZ = torch.full((B, H), K, device=self.dev)

    @torch.no_grad()
    def _call(self, tgtA, tgtZ):
        """One network evaluation; moves future tokens to the target levels."""
        B, C, K = self.B, self.C, self.K
        ha, kha = self.ha, torch.zeros(B, C, self.m.na, dtype=torch.long, device=self.dev)
        if self.mask_past:
            ha, kha = torch.randn_like(ha), kha + K
        A_in, kA_in = torch.cat([ha, self.A], 1), torch.cat([kha, self.kA], 1)
        Z_in = torch.cat([self.hz, self.Z], 1)
        kZ_in = torch.cat([torch.zeros(B, C + 1, dtype=torch.long, device=self.dev), self.kZ], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            Ah, Zh = self.m(A_in, Z_in, kA_in, kZ_in, self.zmask)
        Ah, Zh = Ah.float(), Zh.float()
        self.nfe += 1
        self.A = ddim(self.A, Ah[:, C:], self.kA, tgtA, K, self.shift, self.eta)
        self.kA = tgtA
        if self.joint and self.z_mode == "co":
            self.Z = ddim(self.Z, Zh[:, C + 1:], self.kZ, tgtZ, K, self.shift, self.eta)
            self.kZ = tgtZ
        self.Zh = Zh[:, C + 1:]

    def _advance(self, zn_new=None):
        a = self.A[:, 0]
        self.ha = torch.cat([self.ha[:, 1:], a[:, None]], 1)
        return a


class Wedge(_Base):
    """Rolling wedge. sched: [3,H] levels at lag j for (aL, aR, z) before the call.

    Re-noising watchdog (optional): when `trigger` (bool [B]) fires in act(), every future token is
    forward-noised by `delta` levels (capped at K). Raised tokens then descend `catchup` levels per
    call until back on the wedge; the head always goes to clean, so the budget stays 1 NFE/step.
    surprise_thr: if set (joint model), trigger = normalized |z_pred - z_obs| max-dim > thr.
    """

    def __init__(self, model, B, sched=None, delta=0, catchup=3, surprise_thr=None, **kw):
        super().__init__(model, B, **kw)
        if sched is None:
            sched = wedge_levels(self.H, self.K, 1.0, self.dev)[None].expand(self.m.na + 1, -1)
        self.sched = sched.to(self.dev)
        z = torch.zeros(self.m.na + 1, 1, dtype=torch.long, device=self.dev)
        self.sched_prev = torch.cat([z, self.sched[:, :-1]], 1)  # level after the call (= sched at lag j-1)
        self.delta, self.catchup, self.thr = delta, catchup, surprise_thr
        self.zpred = None
        self.n_trig = torch.zeros(B, device=self.dev)
        self.last_surprise = None

    def _split(self, s):  # [na+1,H] -> ([1,H,na], [1,H])
        return s[:-1].T[None], s[-1][None]

    def reset(self, zn, rest_a):
        self._hist_reset(zn, rest_a)
        K = self.K
        sA, sZ = self._split(self.sched)
        for p in range(1, K):  # warm-up staircase: K-1 calls
            self._call(torch.maximum(sA, torch.tensor(K - p, device=self.dev)).expand(self.B, -1, -1),
                       torch.maximum(sZ, torch.tensor(K - p, device=self.dev)).expand(self.B, -1))
        self.warm_nfe, self.nfe = self.nfe, 0

    def act(self, zn, trigger=None):
        K = self.K
        if self.zpred is not None:
            self.last_surprise = (zn - self.zpred).abs().amax(-1)
            if self.thr is not None:
                trigger = self.last_surprise > self.thr
        self.hz = torch.cat([self.hz[:, 1:], zn[:, None]], 1)
        if trigger is not None and self.delta > 0:
            self.n_trig += trigger.float()
            kA2 = torch.where(trigger[:, None, None], (self.kA + self.delta).clamp(max=K), self.kA)
            kZ2 = torch.where(trigger[:, None], (self.kZ + self.delta).clamp(max=K), self.kZ)
            self.A, self.kA = renoise(self.A, self.kA, kA2, K, self.shift), kA2
            self.Z, self.kZ = renoise(self.Z, self.kZ, kZ2, K, self.shift), kZ2
        sA, sZ = self._split(self.sched)
        pA, pZ = self._split(self.sched_prev)
        tgtA = torch.where(self.kA <= sA, pA, torch.maximum(pA, self.kA - self.catchup))
        tgtZ = torch.where(self.kZ <= sZ, pZ, torch.maximum(pZ, self.kZ - self.catchup))
        tgtA[:, 0] = 0
        tgtZ[:, 0] = 0
        self._call(tgtA, tgtZ)
        self.zpred = self.Zh[:, 0] if self.joint else None  # x0 prediction of z_{t+1}
        a = self._advance()
        fresh = lambda x: torch.cat([x[:, 1:], torch.randn_like(x[:, :1])], 1)
        full = lambda k: torch.cat([k[:, 1:], torch.full_like(k[:, :1], K)], 1)
        self.A, self.Z, self.kA, self.kZ = fresh(self.A), fresh(self.Z), full(self.kA), full(self.kZ)
        return a


class Chunked(_Base):
    """Diffusion-Policy-style: sample the whole horizon from noise in K calls, execute n_exec actions."""

    def __init__(self, model, B, n_exec=1, **kw):
        super().__init__(model, B, **kw)
        self.n_exec, self.i = n_exec, 0

    def reset(self, zn, rest_a):
        self._hist_reset(zn, rest_a)
        self.i = 0
        self.warm_nfe = 0

    def act(self, zn, trigger=None):
        K, B, H = self.K, self.B, self.H
        self.hz = torch.cat([self.hz[:, 1:], zn[:, None]], 1)
        if self.i % self.n_exec == 0:
            self.A, self.Z = torch.randn_like(self.A), torch.randn_like(self.Z)
            self.kA, self.kZ = torch.full_like(self.kA, K), torch.full_like(self.kZ, K)
            for k in range(K - 1, -1, -1):
                self._call(torch.full_like(self.kA, k), torch.full_like(self.kZ, k))
        self.i += 1
        a = self._advance()
        self.A = torch.cat([self.A[:, 1:], self.A[:, -1:]], 1)
        self.Z = torch.cat([self.Z[:, 1:], self.Z[:, -1:]], 1)
        return a


@torch.no_grad()
def rollout(env, ctrl, norm, oracle_trigger=False, record=False):
    rest = norm.a(torch.zeros(ctrl.m.ad, device=ctrl.dev))
    z = env.obs()
    ctrl.reset(norm.z(z), rest)
    traj, sur, zp = [], [], []
    pushed_prev = env.pushed.clone() if oracle_trigger else None
    for _ in range(env.T):
        trig = None
        if oracle_trigger:
            trig = (env.pushed & ~pushed_prev).any(1)
            pushed_prev = env.pushed.clone()
        a = ctrl.act(norm.z(z), trig)
        env.step(norm.ua(a))
        z = env.obs()
        if record:
            traj.append(env.pos.clone())
            zp.append(norm.uz(ctrl.Zh).clone() if record == 'z' else None)
            if getattr(ctrl, "last_surprise", None) is not None:
                sur.append(ctrl.last_surprise.clone())
    return dict(traj=torch.stack(traj, 1) if traj else None, surprise=torch.stack(sur, 1) if sur else None,
                nfe_per_action=ctrl.nfe / env.T, warm_nfe=ctrl.warm_nfe,
                zpred=torch.stack(zp, 1) if zp and zp[0] is not None else None)
