"""C21 delusion T-maze: train a small joint model per data arm, evaluate closed loop.

Metrics per (data arm, controller):
  success          : ends at the cued goal without crossing the divider on the wrong side
  lean             : mean |x| when the cue is revealed (how far the policy committed without information)
  conflict         : fraction of episodes whose lean (|x|>0.05) contradicts the revealed cue
  succ_conflict    : success within conflict episodes (does the observed cue override the self-inferred one?)
  wm_delusion      : corr(sign of the cue the model predicts one step before the reveal, sign of own x);
                     the truth under intervention is 0 (own lean carries no information about the cue)
  wm_cue_acc       : how often that predicted cue matches the true cue (0.5 = honest ignorance)
"""
import argparse, json, time, torch, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rw import tmaze
from rw.model import train, wedge_levels
from rw.control import Wedge, Chunked, rollout

dev = "cuda"
DATA = {"markov": dict(expert="markov"), "priv": dict(expert="priv"),
        "priv+push": dict(expert="priv", p_push=0.5), "priv+blind": dict(expert="priv", p_blind=0.5),
        "priv+push+blind": dict(expert="priv", p_push=0.5, p_blind=0.5)}

p = argparse.ArgumentParser()
p.add_argument("--data", default=",".join(DATA))
p.add_argument("--seeds", default="0")
p.add_argument("--steps", type=int, default=10000)
p.add_argument("--n", type=int, default=10000)
p.add_argument("--B", type=int, default=2000)
p.add_argument("--gamma", type=float, default=0.5)
p.add_argument("--out", default="runs/s0_tmaze.jsonl")
a = p.parse_args()

for seed in map(int, a.seeds.split(",")):
    for name in a.data.split(","):
        t0 = time.time()
        Z, A, env = tmaze.collect(a.n, dev, seed=500 + seed, **DATA[name])
        ok = env.success()
        model, norm = train(Z[ok], A[ok], joint=True, steps=a.steps, seed=seed, d=128, L=4)
        print(f"[{name} seed {seed}] trained in {time.time()-t0:.0f}s on {int(ok.sum())} demos", flush=True)
        ctrls = {"chunk1": lambda mp: Chunked(model, a.B, n_exec=1, mask_past=mp),
                 "wedge": lambda mp: Wedge(model, a.B, mask_past=mp,
                                           sched=wedge_levels(model.H, model.K, a.gamma, dev)[None].expand(2, -1)),
                 # surprise watchdog: |z_pred - z_obs| > 1 normalized unit -> add 11 noise levels to every token
                 "wedge+renoise": lambda mp: Wedge(model, a.B, mask_past=mp, delta=11, surprise_thr=1.0,
                                                   sched=wedge_levels(model.H, model.K, a.gamma, dev)[None].expand(2, -1))}
        for cn, mk in ctrls.items():
            for mp in (False, True):
                env = tmaze.TMaze(a.B, dev, 9000 + seed)  # cue random; no pushes at test time
                ctrl = mk(mp)
                info = rollout(env, ctrl, norm, record="z")
                succ, xr, u = env.success(), env.x_reveal, env.u
                conflict = (xr.abs() > 0.05) & (xr.sign() != u)
                tr = (env.t_reveal - 1).clamp(min=0)                      # call index that predicted the reveal obs
                cue_pred = info["zpred"][torch.arange(a.B), tr, 0, 2]
                x_before = torch.where(tr > 0, info["traj"][torch.arange(a.B), (tr - 1).clamp(min=0), 0, 0], torch.zeros_like(xr))
                cc = lambda p, q: torch.corrcoef(torch.stack([p, q]))[0, 1].item()
                row = dict(data=name, seed=seed, ctrl=cn, mask_past=mp, success=100 * succ.float().mean().item(),
                           lean=xr.abs().mean().item(), conflict=100 * conflict.float().mean().item(),
                           succ_conflict=100 * succ[conflict].float().mean().item() if conflict.any() else float("nan"),
                           wm_delusion=cc(cue_pred.sign(), x_before.sign()), wm_cue_acc=100 * (cue_pred.sign() == u).float().mean().item(),
                           wm_cue_abs=cue_pred.abs().mean().item(),
                           trig_per_ep=getattr(ctrl, "n_trig", torch.zeros(1)).mean().item())
                open(a.out, "a").write(json.dumps(row) + "\n")
                print("  " + " ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items() if k not in ("data", "seed")), flush=True)
