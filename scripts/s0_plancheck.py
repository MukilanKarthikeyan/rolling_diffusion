"""Open-loop check of the model's joint plan distribution: sample the 16-step plan from the start
state (phi = 0) with the synchronized sampler and read each arm's side from its net lateral motion.
Target: LL .65 LR .05 RL .05 RR .25, no undecided plans, predicted states on the same side as actions."""
import sys, os, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rw.env import TwoArmFork, MODE_P
from rw.control import Chunked
from s0_eval import load, dev

for path in sys.argv[1:]:
    m, norm, joint = load(path)
    for eta in (0.0, 1.0):
        B = 4000
        env = TwoArmFork(B, dev, 0, phi=0); env.clear_events()
        c = Chunked(m, B, n_exec=16, joint=joint, eta=eta)
        c.reset(norm.z(env.obs()), norm.a(torch.zeros(2, device=dev)))
        c.act(norm.z(env.obs()))
        a = norm.ua(torch.cat([c.ha[:, -1:], c.A[:, :-1]], 1))      # the 16 planned actions
        cs = a[..., 0].cumsum(1)                                     # lateral path of each arm
        xl = cs.gather(1, cs.abs().argmax(1, keepdim=True)).squeeze(1)  # signed peak lateral excursion
        side = (xl > 0).long()
        tab = torch.bincount(side[:, 0] * 2 + side[:, 1], minlength=4).float() / B
        print(f"{os.path.basename(path)} eta={eta}: LL/LR/RL/RR {[round(v, 3) for v in tab.tolist()]} agree {tab[0] + tab[3]:.3f} "
              f"tv {0.5 * (tab - MODE_P.to(dev)).abs().sum():.3f} undecided {(xl.abs() < 0.3).any(1).float().mean():.3f}", flush=True)
