"""Delusion T-maze (C21). One agent walks up a corridor and must end on the cued side of a divider.

The cue u (+-1) appears in the observation only once y >= Y_R ("visible en route"). Experts:
  markov : does not know u before the reveal; stays centred, then follows the cue.
  priv   : knows u from the start and leans toward it early (its actions leak u).
  blind  : leans early toward a random side unrelated to u, then follows the cue (stands in for
           on-policy / cue-blind data).
p_push adds lateral pushes before the reveal (perturbation data): position stops implying the cue.

A policy cloned from `priv` data sees its own early lean as evidence about u (self-delusion). The
test is what it does when the revealed cue contradicts its lean, and whether its predicted cue
(world-model slice) follows its own lean instead of being 50/50.
"""
import torch

SD, NA, AD = 3, 1, 2
Y_R, Y_D, X_LEAN, LEAN, VMAX = 0.6, 1.1, 0.3, 0.03, 0.1
GOAL_X, GOAL_Y = 0.6, 1.7
SIG_P, SIG_A = 0.01, 0.004


class TMaze:
    def __init__(self, B, device="cpu", seed=0, expert="priv", p_push=0.0, p_blind=0.0, T=24):
        self.B, self.dev, self.T, self.t = B, device, T, 0
        g = self.g = torch.Generator(device=device).manual_seed(seed)
        U = lambda *s: torch.rand(*s, generator=g, device=device)
        sgn = lambda x: torch.where(x >= 0, 1.0, -1.0)
        self.u = sgn(U(B) - 0.5)
        self.pos = torch.zeros(B, 1, 2, device=device)
        self.pos[:, 0, 0] = 0.02 * torch.randn(B, generator=g, device=device)
        blind = U(B) < p_blind
        lean = {"priv": self.u, "markov": torch.zeros(B, device=device), "blind": sgn(U(B) - 0.5)}[expert]
        self.lean_side = torch.where(blind, sgn(U(B) - 0.5), lean)
        self.push_t = torch.where(U(B) < p_push, torch.randint(1, 6, (B,), generator=g, device=device), -1)
        self.push_dx = sgn(U(B) - 0.5) * (0.15 + 0.25 * U(B))
        self.wrong = torch.zeros(B, dtype=torch.bool, device=device)
        self.pushed = torch.zeros(B, 1, dtype=torch.bool, device=device)
        self.x_reveal = torch.full((B,), float("nan"), device=device)
        self.t_reveal = torch.full((B,), -1, dtype=torch.long, device=device)

    def obs(self):
        x, y = self.pos[:, 0, 0], self.pos[:, 0, 1]
        return torch.stack([x, y, self.u * (y >= Y_R)], 1)

    def step(self, a):
        self.pos = self.pos + a.clamp(-0.12, 0.12) + SIG_P * torch.randn(self.pos.shape, generator=self.g, device=self.dev)
        self.t += 1
        m = self.t == self.push_t
        self.pos[:, 0, 0] += self.push_dx * m
        self.pushed[:, 0] |= m
        x, y = self.pos[:, 0, 0], self.pos[:, 0, 1]
        first = (y >= Y_R) & (self.t_reveal < 0)
        self.x_reveal = torch.where(first, x, self.x_reveal)
        self.t_reveal = torch.where(first, self.t, self.t_reveal)
        self.wrong |= (y >= Y_D) & (x * self.u < 0)
        self.at_goal = ((x - self.u * GOAL_X) ** 2 + (y - GOAL_Y) ** 2) < 0.15 ** 2

    def demo_action(self, z):
        x, y = self.pos[:, 0, 0], self.pos[:, 0, 1]
        revealed = y >= Y_R
        ax_pre = torch.where(self.lean_side == 0, -0.5 * x, (X_LEAN * self.lean_side - x).clamp(-LEAN, LEAN))
        ax_post = (X_LEAN * self.u - x).clamp(-VMAX, VMAX)
        a_corr = torch.stack([torch.where(revealed, ax_post, ax_pre), torch.full_like(x, VMAX)], -1)
        dx, dy = self.u * GOAL_X - x, GOAL_Y - y
        sc = (VMAX / (dx ** 2 + dy ** 2).sqrt().clamp(min=1e-6)).clamp(max=1.0)
        a_goal = torch.stack([dx * sc, dy * sc], -1)
        a = torch.where((y >= Y_D)[:, None], a_goal, a_corr)
        return (a + SIG_A * torch.randn(a.shape, generator=self.g, device=self.dev))[:, None]

    def success(self):
        return self.at_goal & ~self.wrong


def collect(N, device="cpu", seed=0, **kw):
    env = TMaze(N, device, seed, **kw)
    Z, A = [env.obs()], []
    for _ in range(env.T):
        a = env.demo_action(Z[-1])
        env.step(a)
        A.append(a.clamp(-0.12, 0.12))
        Z.append(env.obs())
    return torch.stack(Z, 1), torch.stack(A, 1), env
