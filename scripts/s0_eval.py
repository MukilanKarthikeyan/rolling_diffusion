"""Stage 0: closed-loop evaluation grid on TwoArm-Fork. Appends JSON lines to --out."""
import argparse, json, time, torch, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rw.env import TwoArmFork, summarize, SD, AD
from rw.model import DFModel, Norm, wedge_levels
from rw.control import Wedge, Chunked, rollout

dev = "cuda"


def load(path):
    ck = torch.load(path, map_location=dev)
    m = DFModel(**ck.get("cfg", dict(sd=SD, ad=AD))).to(dev)
    m.load_state_dict(ck["model"])
    return m.eval(), Norm.load(ck["norm"]), ck["joint"]


def make_env(B, seed, phi, cond):
    env = TwoArmFork(B, dev, seed, phi=phi)
    env.clear_events()
    if cond != "nominal":
        kind, arm = cond[:-1], {"L": 0, "R": 1}[cond[-1]]
        getattr(env, "set_" + kind)(arm)
    return env


def sched(H, K, gL=1.0, gR=1.0, gZ=1.0):
    return torch.stack([wedge_levels(H, K, g, dev) for g in (gL, gR, gZ)])


def make_ctrl(arm, model, joint, B, thr=None):
    """arm spec: 'chunk1', 'chunk8', 'wedge', 'wedge:g=0.5', 'wedge:gL=2,gR=0.5', 'wedge:zmask',
    'wedge:mp' (mask past actions), 'wedge:d=7' (re-noise +7 on trigger; ':oracle' for oracle trigger)."""
    name, *opts = arm.split(":")
    kv = dict(o.split("=") if "=" in o else (o, "1") for o in ",".join(opts).split(",") if o)
    kw = dict(joint=joint, mask_past="mp" in kv, z_mode="mask" if "zmask" in kv else "co", eta=float(kv.get("eta", 0)))
    if name.startswith("chunk"):
        return Chunked(model, B, n_exec=int(name[5:]), **kw), False
    g = float(kv.get("g", 1.0))
    s = sched(model.H, model.K, float(kv.get("gL", g)), float(kv.get("gR", g)), float(kv.get("gZ", min(float(kv.get("gL", g)), float(kv.get("gR", g))))))
    oracle = "oracle" in kv
    return Wedge(model, B, sched=s, delta=int(kv.get("d", 0)), catchup=int(kv.get("cu", 3)),
                 surprise_thr=None if oracle or "d" not in kv else thr, **kw), oracle


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--arms", default="wedge")
    p.add_argument("--phis", default="0,8,16,24")
    p.add_argument("--conds", default="nominal,pushL,pushR,jumpL,jumpR,glitchL,glitchR")
    p.add_argument("--B", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--thr", type=float, default=None)
    p.add_argument("--out", default="runs/s0_eval.jsonl")
    a = p.parse_args()
    model, norm, joint = load(a.ckpt)
    for arm in a.arms.split(";"):
        for phi in map(int, a.phis.split(",")):
            for cond in a.conds.split(","):
                t0 = time.time()
                env = make_env(a.B, 10_000 + a.seed, phi, cond)
                ctrl, oracle = make_ctrl(arm, model, joint, a.B, a.thr)
                info = rollout(env, ctrl, norm, oracle_trigger=oracle)
                row = dict(ckpt=os.path.basename(a.ckpt), joint=joint, arm=arm, phi=phi, cond=cond, B=a.B, seed=a.seed,
                           nfe=info["nfe_per_action"], warm=info["warm_nfe"], **summarize(env))
                if hasattr(ctrl, "n_trig"):
                    row["trig_per_ep"] = ctrl.n_trig.mean().item()
                with open(a.out, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"{arm:18s} phi={phi:2d} {cond:8s} both={row['succ_both']:5.1f} L={row['succ_L']:5.1f} R={row['succ_R']:5.1f} "
                      f"col={row['collide']:4.1f} corr={row['corr_viol']:4.1f} nogoal={row['no_goal']:4.1f} "
                      f"leftL={row['left_L']:4.1f} agree={row['agree']:4.1f} tv={row['tv']:.3f} sw={row['spurious_switch']:.2f} "
                      f"nfe={row['nfe']:.1f} [{time.time()-t0:.0f}s]", flush=True)
