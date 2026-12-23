"""Stage 0: train a DF model on TwoArm-Fork demonstrations."""
import argparse, time, torch, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rw.env import collect
from rw.model import train

p = argparse.ArgumentParser()
p.add_argument("--joint", type=int, default=1)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--steps", type=int, default=20000)
p.add_argument("--n", type=int, default=20000)
p.add_argument("--bs", type=int, default=256)
p.add_argument("--out", default=None)
p.add_argument("--shift", type=float, default=1.0)
a = p.parse_args()
dev = "cuda"
Z, A, env = collect(int(a.n * 1.02), dev, seed=1000 + a.seed)
ok = env.metrics()["both"]
Z, A = Z[ok][:a.n], A[ok][:a.n]
print(f"demos {len(Z)} (expert success {100*ok.float().mean():.2f}%)", flush=True)
t0 = time.time()
model, norm = train(Z, A, joint=bool(a.joint), steps=a.steps, bs=a.bs, seed=a.seed, shift=a.shift,
                    log=lambda s: print(s, f"[{time.time()-t0:.0f}s]", flush=True))
out = a.out or f"runs/s0_{'joint' if a.joint else 'act'}_sh{a.shift:g}_n{a.n}_s{a.seed}.pt"
torch.save(dict(cfg=model.cfg, model=model.state_dict(), norm=norm.state(), joint=bool(a.joint), args=vars(a)), out)
print("saved", out, "params", sum(p.numel() for p in model.parameters()))
