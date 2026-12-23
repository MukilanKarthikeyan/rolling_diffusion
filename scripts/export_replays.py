"""Record closed-loop rollouts (trajectories, the model's predicted future, re-noise triggers) for the
replay page. Writes artifact/data.json. TwoArm-Fork uses the saved seed-0 checkpoints; the T-maze
models are retrained (seed 0, same settings as s0_tmaze.py) because that script does not save them."""
import sys, os, json, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rw import tmaze, env as fork
from rw.model import train, wedge_levels
from rw.control import Wedge, Chunked
from s0_eval import load, make_env, make_ctrl, dev

NE, B = 6, 500
q = lambda x, s=1000: (x * s).round().long().tolist()


@torch.no_grad()
def run(env, ctrl, norm, oracle=False):
    """Returns per-step tensors for the first NE episodes."""
    z = env.obs(); pos, plan, trig, ox = [env.pos[:NE].clone()], [], [], []
    if ctrl is not None:
        ctrl.reset(norm.z(z), norm.a(torch.zeros(ctrl.m.ad, device=dev)))
    pp = env.pushed.clone()
    for _ in range(env.T):
        if ctrl is None:
            a = env.demo_action(z)
        else:
            tr = None
            if oracle:
                tr = (env.pushed & ~pp).any(1); pp = env.pushed.clone()
            n0 = ctrl.n_trig.clone() if hasattr(ctrl, "n_trig") else None
            a = norm.ua(ctrl.act(norm.z(z), tr))
            trig.append(((ctrl.n_trig - n0) > 0)[:NE] if n0 is not None else torch.zeros(NE, dtype=torch.bool, device=dev))
            if ctrl.joint:
                zz = norm.uz(ctrl.Zh if isinstance(ctrl, Wedge) else ctrl.Z)[:NE, ::2]
                plan.append(zz[..., :2 * ctrl.m.na])
        if hasattr(env, "ox"): ox.append(env.ox[:NE].clone())
        env.step(a); z = env.obs(); pos.append(env.pos[:NE].clone())
    out = dict(pos=q(torch.stack(pos, 1).flatten(2)))
    if plan: out["plan"] = q(torch.stack(plan, 1), 100)
    if trig: out["trig"] = [t.nonzero().flatten().tolist() for t in torch.stack(trig, 1)]
    if ox: out["ox"] = q(torch.stack(ox, 1))
    return out


data = dict(fork=dict(geom=dict(y_obst=fork.Y_OBST, r_obst=fork.R_OBST, y_c0=fork.Y_C0, y_c1=fork.Y_C1, w=fork.W_CORR,
                                goal=fork.GOAL, T=72), cells=[]),
            tmaze=dict(geom=dict(y_r=tmaze.Y_R, y_d=tmaze.Y_D, gx=tmaze.GOAL_X, gy=tmaze.GOAL_Y, T=24), cells=[]))

# ---- TwoArm-Fork
J = load("runs/s0_joint_sh1_n20000_s0.pt"); A = load("runs/s0_act_sh1_n20000_s0.pt")
ARMS = [("expert", None, None), ("chunk1", J, "chunk1"), ("chunk8", J, "chunk8"), ("wedge1", J, "wedge:g=1"),
        ("wedge03", J, "wedge:g=0.3"), ("wedge03rn", J, "wedge:g=0.3,d=7"), ("act03", A, "wedge:g=0.3")]
PHI = 16
for cond in ("nominal", "pushR", "jumpR"):
    for key, mdl, spec in ARMS:
        e = make_env(B, 7, PHI, cond)
        if mdl is None:
            r = run(e, None, None)
        else:
            m, norm, joint = mdl
            ctrl, oracle = make_ctrl(spec, m, joint, B, 0.5)
            r = run(e, ctrl, norm, oracle)
        mt = e.metrics()
        r.update(task="fork", cond=cond, ctrl=key, n=B, rate=round(100 * mt["both"].float().mean().item(), 1),
                 ok=mt["ok"][:NE].long().tolist(), collided=mt["collided"][:NE].long().tolist(),
                 start=e.start[:NE].tolist(), ev_t=(e.imp_t if cond == "pushR" else e.jump_t)[:NE].tolist())
        data["fork"]["cells"].append(r)
        print("fork", cond, key, r["rate"], flush=True)

# ---- T-maze
DATA = {"markov": dict(expert="markov"), "priv": dict(expert="priv"), "priv+push": dict(expert="priv", p_push=0.5)}
for name, kw in DATA.items():
    Z, Ac, e0 = tmaze.collect(10000, dev, seed=500, **kw)
    ok = e0.success()
    model, norm = train(Z[ok], Ac[ok], joint=True, steps=10000, seed=0, d=128, L=4)
    s = wedge_levels(model.H, model.K, 0.5, dev)[None].expand(2, -1)
    C = {"expert": lambda: None, "chunk1": lambda: Chunked(model, B, n_exec=1), "wedge": lambda: Wedge(model, B, sched=s),
         "wedge_rn": lambda: Wedge(model, B, sched=s, delta=11, surprise_thr=1.0)}
    if name == "priv+push":
        C["chunk1_mp"] = lambda: Chunked(model, B, n_exec=1, mask_past=True)
        C["wedge_rn_mp"] = lambda: Wedge(model, B, sched=s, delta=11, surprise_thr=1.0, mask_past=True)
    for key, mk in C.items():
        e = tmaze.TMaze(B, dev, 9000, **(kw if key == "expert" else {}))
        r = run(e, mk(), norm)
        xr, u = e.x_reveal, e.u
        conf = (xr.abs() > 0.05) & (xr.sign() != u)
        r.update(task="tmaze", cond=name, ctrl=key, n=B, rate=round(100 * e.success().float().mean().item(), 1),
                 ok=e.success()[:NE].long().tolist(), u=u[:NE].tolist(), t_reveal=e.t_reveal[:NE].tolist(),
                 conflict=conf[:NE].long().tolist(),
                 rate_conflict=round(100 * e.success()[conf].float().mean().item(), 1) if conf.any() else None)
        data["tmaze"]["cells"].append(r)
        print("tmaze", name, key, r["rate"], r["rate_conflict"], flush=True)

s = json.dumps(data, separators=(",", ":"))
open("artifact/data.json", "w").write(s)
print("bytes", len(s))
