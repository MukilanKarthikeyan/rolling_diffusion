"""TwoArm-Fork: Stage 0 toy with a known demonstrator distribution.

Two 2D point agents ("arms"), each in its own lane (local frame). Each arm:
  wait (right arm starts phi steps late) -> approach straight -> fork around an
  obstacle on a chosen side -> reach the entry of a tight "grasp corridor" at the
  object -> traverse the corridor slowly -> carry to the goal.

Sides are sampled jointly: P(left)=0.7 per arm, P(agree)=0.9
  => P(LL)=.65, P(LR)=.05, P(RL)=.05, P(RR)=.25.   (left = negative x, side=-1)

Disturbances: process noise; lateral impulses during approach/fork (the
demonstrator switches side only when pushed across the centerline); object jumps
before the corridor (demonstrator retargets); observation glitches inside the
corridor (demonstrator ignores them: it latched the object position at entry).

Everything is batched on one torch device. The env tracks success geometrically,
independent of the demonstrator's internal phase machine, so any policy can drive it.
"""
import torch

SD, AD = 7, 2  # obs dim: posL(2) posR(2) ox_obs(2) countdown(1); action dim per arm
MODE_P = torch.tensor([0.65, 0.05, 0.05, 0.25])  # LL, LR, RL, RR
PHI_MAX = 24

# geometry
Y_FORK, Y_OBST, R_OBST, X_SIDE = 0.55, 1.1, 0.18, 0.5
Y_ENTRY, Y_C0, Y_C1, Y_EXIT, W_CORR = 1.66, 1.70, 2.10, 2.12, 0.06
GOAL = (0.0, 2.8)
VMAX, VCORR, A_CLIP = 0.1, 0.05, 0.12
SIG_P, SIG_A = 0.01, 0.004
X_FLIP = 0.15


def _sgn(x):
    return torch.where(x >= 0, 1.0, -1.0)


class TwoArmFork:
    def __init__(self, B, device="cpu", seed=0, phi=None, T=72,
                 p_imp=0.3, p_jump=0.3, p_glitch=0.3):
        self.B, self.dev, self.T = B, device, T
        g = self.g = torch.Generator(device=device).manual_seed(seed)
        U = lambda *s: torch.rand(*s, generator=g, device=device)
        self.t = 0
        self.pos = torch.zeros(B, 2, 2, device=device)
        self.pos[..., 0] = 0.02 * torch.randn(B, 2, generator=g, device=device)
        self.ox = U(B, 2) * 0.4 - 0.2
        if phi is None:
            phi_b = torch.randint(0, 4, (B,), generator=g, device=device) * 8
        else:
            phi_b = torch.full((B,), int(phi), device=device)
        self.start = torch.stack([torch.zeros_like(phi_b), phi_b], 1)  # [B,2]
        # demonstrator's hidden state
        m = torch.multinomial(MODE_P.to(device), B, True, generator=g)
        self.mode0 = m
        self.side = torch.stack([torch.where(m < 2, -1.0, 1.0),
                                 torch.where(m % 2 == 0, -1.0, 1.0)], 1)
        self.phase = torch.zeros(B, 2, dtype=torch.long, device=device)
        self.nfork = torch.zeros(B, 2, device=device)
        self.latch = torch.zeros(B, 2, device=device)
        # scheduled events (absolute step; -1 = none)
        none = torch.full((B, 2), -1, dtype=torch.long, device=device)
        rel = lambda lo, hi: torch.randint(lo, hi, (B, 2), generator=g, device=device) + self.start
        self.imp_t = torch.where(U(B, 2) < p_imp, rel(2, 10), none)
        self.imp_dx = _sgn(U(B, 2) - 0.5) * (0.15 + 0.35 * U(B, 2))
        self.imp_cross = torch.zeros(B, 2, dtype=torch.bool, device=device)
        self.jump_t = torch.where(U(B, 2) < p_jump, rel(4, 20), none)
        self.jump_ox = U(B, 2) * 0.4 - 0.2
        self.glitch_off = torch.where(U(B, 2) < p_glitch, torch.randint(1, 5, (B, 2), generator=g, device=device), none)
        self.glitch_dx = _sgn(U(B, 2) - 0.5) * (0.1 + 0.2 * U(B, 2))
        self.corr_t = torch.full((B, 2), -1, dtype=torch.long, device=device)
        # trackers
        Z = lambda dt=torch.bool: torch.zeros(B, 2, dtype=dt, device=device)
        self.collided, self.corr_viol, self.pushed, self.jumped, self.glitched = Z(), Z(), Z(), Z(), Z()
        self.pass_side, self.commit_side = Z(torch.float), Z(torch.float)
        self.t_pass = torch.full((B, 2), -1, dtype=torch.long, device=device)
        self.t_goal = torch.full((B, 2), -1, dtype=torch.long, device=device)

    # ---- scripted events for evaluation -------------------------------------------------
    def clear_events(self):
        for k in ("imp_t", "jump_t", "glitch_off"):
            getattr(self, k).fill_(-1)

    def set_push(self, arm, rel_t=8):
        """Push `arm` across the centerline (to |x|=0.25 on the other side) at start+rel_t."""
        self.imp_t[:, arm] = self.start[:, arm] + rel_t
        self.imp_cross[:, arm] = True

    def set_jump(self, arm, rel_t=16, dx=0.25):
        self.jump_t[:, arm] = self.start[:, arm] + rel_t
        self.jump_ox[:, arm] = torch.where(self.ox[:, arm] > 0, self.ox[:, arm] - dx, self.ox[:, arm] + dx)

    def set_glitch(self, arm, off=2, dx=0.25):
        self.glitch_off[:, arm] = off
        self.glitch_dx[:, arm] = dx * _sgn(self.glitch_dx[:, arm])

    # ---- observation / dynamics ----------------------------------------------------------
    def glitch_active(self):
        return (self.glitch_off >= 0) & (self.corr_t >= self.glitch_off) & (self.corr_t <= self.glitch_off + 1)

    def obs(self):
        ga = self.glitch_active()
        self.glitched |= ga
        ox_obs = self.ox + self.glitch_dx * ga
        cd = (self.start[:, 1:] - self.t).clamp(min=0).float() / PHI_MAX
        return torch.cat([self.pos.flatten(1), ox_obs, cd], 1)

    def step(self, a):
        a = a.clamp(-A_CLIP, A_CLIP)
        self.pos = self.pos + a + SIG_P * torch.randn(self.pos.shape, generator=self.g, device=self.dev)
        self.t += 1
        x, y = self.pos[..., 0], self.pos[..., 1]
        m = (self.t == self.imp_t) & (y < 0.8)
        dx = torch.where(self.imp_cross, -_sgn(x) * (x.abs() + 0.25), self.imp_dx)
        self.pos[..., 0] = x = x + dx * m
        self.pushed |= m
        m = (self.t == self.jump_t) & (y < 1.6)
        self.ox = torch.where(m, self.jump_ox, self.ox)
        self.jumped |= m
        self.corr_t = torch.where(y >= Y_C0, self.corr_t + 1, self.corr_t)
        # trackers
        self.collided |= (x ** 2 + (y - Y_OBST) ** 2) < R_OBST ** 2
        self.corr_viol |= (y >= Y_C0) & (y < Y_C1) & ((x - self.ox).abs() > W_CORR)
        first = (self.commit_side == 0) & (x.abs() > X_FLIP) & (y < Y_OBST)
        self.commit_side = torch.where(first, _sgn(x), self.commit_side)
        first = (self.pass_side == 0) & (y >= Y_OBST)
        self.pass_side = torch.where(first, _sgn(x), self.pass_side)
        self.t_pass = torch.where(first, self.t, self.t_pass)
        at_goal = ((x - GOAL[0]) ** 2 + (y - GOAL[1]) ** 2) < 0.1 ** 2
        self.t_goal = torch.where(at_goal & (self.t_goal < 0), self.t, self.t_goal)
        self.at_goal = at_goal

    # ---- scripted demonstrator -----------------------------------------------------------
    def demo_action(self, z):
        """Expert action from the current observation z and its own hidden state."""
        x, y = self.pos[..., 0], self.pos[..., 1]
        ox_obs = z[:, 4:6]
        ph = self.phase
        ph = torch.where((ph == 0) & (self.t >= self.start), 1, ph)
        ph = torch.where((ph == 1) & (y >= Y_FORK), 2, ph)
        flip = (ph >= 1) & (ph <= 2) & (self.side * x < -X_FLIP)
        self.side = torch.where(flip, -self.side, self.side)
        ph = torch.where((ph == 2) & (y >= Y_OBST - 0.05), 3, ph)
        d_ent = ((ox_obs - x) ** 2 + (Y_ENTRY - y) ** 2).sqrt()
        ent = (ph == 3) & (d_ent < 0.03)
        self.latch = torch.where(ent, ox_obs, self.latch)
        ph = torch.where(ent, 4, ph)
        ph = torch.where((ph == 4) & (y >= Y_EXIT), 5, ph)
        d_goal = ((GOAL[0] - x) ** 2 + (GOAL[1] - y) ** 2).sqrt()
        self.phase = ph

        def toward(tx, ty, v):
            dx, dy = tx - x, ty - y
            sc = (v / (dx ** 2 + dy ** 2).sqrt().clamp(min=1e-6)).clamp(max=1.0)
            return torch.stack([dx * sc, dy * sc], -1)

        a0 = torch.stack([torch.zeros_like(x), -0.5 * y], -1)  # hold at the start line while waiting
        a1 = torch.stack([-0.5 * x, torch.full_like(x, VMAX)], -1)
        cap = (0.02 * (self.nfork + 1)).clamp(max=VMAX)
        a2 = torch.stack([torch.maximum(torch.minimum(self.side * X_SIDE - x, cap), -cap), torch.full_like(x, 0.07)], -1)
        self.nfork = self.nfork + (ph == 2)
        a3 = toward(ox_obs, torch.full_like(x, Y_ENTRY), VMAX)
        a4 = torch.stack([(self.latch - x).clamp(-0.03, 0.03), torch.full_like(x, VCORR)], -1)
        a5 = toward(torch.full_like(x, GOAL[0]), torch.full_like(x, GOAL[1]), VMAX)
        a = a0
        for k, ak in ((1, a1), (2, a2), (3, a3), (4, a4), (5, a5)):  # phase 5 also holds at the goal
            a = torch.where((ph == k)[..., None], ak, a)
        return a + SIG_A * torch.randn(a.shape, generator=self.g, device=self.dev)

    # ---- metrics -------------------------------------------------------------------------
    def metrics(self):
        ok = self.at_goal & ~self.collided & ~self.corr_viol  # [B,2]
        switched = (self.commit_side != 0) & (self.pass_side != 0) & (self.commit_side != self.pass_side)
        mode = (self.pass_side[:, 0] > 0).long() * 2 + (self.pass_side[:, 1] > 0).long()
        return dict(ok=ok, both=ok.all(1), collided=self.collided, corr_viol=self.corr_viol, reached=self.at_goal,
                    switched=switched, pushed=self.pushed, passed=self.pass_side != 0,
                    mode=mode, t_goal=self.t_goal, pass_side=self.pass_side)


def collect(N, device="cpu", seed=0, **kw):
    """Roll out the demonstrator. Returns Z [N,T+1,SD], A [N,T,2,AD], env (for metrics)."""
    env = TwoArmFork(N, device, seed, **kw)
    Z, A = [env.obs()], []
    for _ in range(env.T):
        a = env.demo_action(Z[-1])
        env.step(a)
        A.append(a.clamp(-A_CLIP, A_CLIP))
        Z.append(env.obs())
    return torch.stack(Z, 1), torch.stack(A, 1), env


def summarize(env, nominal_ref=True):
    """Scalar summary of an episode batch (percentages)."""
    m = env.metrics()
    f = lambda x: 100 * x.float().mean().item()
    table = torch.bincount(m["mode"][m["passed"].all(1)], minlength=4).float()
    table = table / table.sum().clamp(min=1)
    clean = ~m["pushed"]
    out = dict(
        succ_L=f(m["ok"][:, 0]), succ_R=f(m["ok"][:, 1]), succ_both=f(m["both"]),
        collide=f(m["collided"].any(1)), corr_viol=f(m["corr_viol"].any(1)), no_goal=f(~m["reached"].all(1)),
        left_L=100 * (table[0] + table[1]).item(), left_R=100 * (table[0] + table[2]).item(),
        agree=100 * (table[0] + table[3]).item(),
        tv=0.5 * (table - MODE_P.to(table.device)).abs().sum().item(),
        spurious_switch=100 * (m["switched"] & clean).float().sum().item() / clean.float().sum().clamp(min=1).item(),
        table=[round(v, 4) for v in table.tolist()],
    )
    return out
