"""How good is the joint model in each query mode? Held-out demonstrator windows, open loop.
Modes (context always clean): fd = future actions given, predict observations (forward dynamics);
id = future observations given, predict actions (inverse dynamics); joint = both from noise;
obs = observations only (action tokens left as noise); pol = actions only (obs tokens left as noise).
Reports position RMSE per lag (env units; per-step process noise is 0.01) and action RMSE (per-step
action noise 0.004), against copy-last / constant-velocity baselines and the noise floor."""
import sys, os, json, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rw.env import collect, SIG_P, SIG_A
from rw.model import ddim
from s0_eval import load, dev

LAGS = [1, 2, 4, 8, 16]
path = sys.argv[1]
m, norm, joint = load(path)
C, H, K = m.C, m.H, m.K
Z, A, env = collect(3000, dev, seed=999)
T = A.shape[1]
g = torch.Generator(device=dev).manual_seed(0)
t0 = torch.randint(C, T - H, (Z.shape[0],), device=dev, generator=g)
iz = t0[:, None] + torch.arange(-C, H + 1, device=dev)
ia = t0[:, None] + torch.arange(-C, H, device=dev)
b = torch.arange(Z.shape[0], device=dev)[:, None]
Zw, Aw = Z[b, iz], A[b, ia]                      # [B,21,7], [B,20,2,2]
Zn, An = norm.z(Zw), norm.a(Aw)
B = Zn.shape[0]


@torch.no_grad()
def run(den_z, den_a, give_z, give_a, steps):
    """Synchronized sampling of the future tokens chosen by den_*; give_* = clean truth; else stay noise."""
    Zc, Ac = Zn.clone(), An.clone()
    kZ = torch.zeros(B, C + H + 1, dtype=torch.long, device=dev); kA = torch.zeros(B, C + H, m.na, dtype=torch.long, device=dev)
    if not give_z: Zc[:, C + 1:] = torch.randn_like(Zc[:, C + 1:]); kZ[:, C + 1:] = K
    if not give_a: Ac[:, C:] = torch.randn_like(Ac[:, C:]); kA[:, C:] = K
    Zh = Ah = None
    for i in range(steps):
        k2 = K - (i + 1) * K // steps
        with torch.autocast("cuda", dtype=torch.bfloat16):
            Ah, Zh = m(Ac, Zc, kA, kZ)
        Ah, Zh = Ah.float(), Zh.float()
        if den_z:
            t = torch.full_like(kZ[:, C + 1:], k2)
            Zc[:, C + 1:] = ddim(Zc[:, C + 1:], Zh[:, C + 1:], kZ[:, C + 1:], t, K, m.shift); kZ[:, C + 1:] = t
        if den_a:
            t = torch.full_like(kA[:, C:], k2)
            Ac[:, C:] = ddim(Ac[:, C:], Ah[:, C:], kA[:, C:], t, K, m.shift); kA[:, C:] = t
    zp = norm.uz(Zc[:, C + 1:] if (den_z and steps > 1) else Zh[:, C + 1:])
    ap = norm.ua(Ac[:, C:] if (den_a and steps > 1) else Ah[:, C:])
    return zp, ap


def prmse(zp):  # position RMSE per lag (dims 0..3), per coordinate
    e = ((zp[..., :4] - Zw[:, C + 1:, :4]) ** 2).mean((0, 2)).sqrt()
    return [round(e[j - 1].item(), 4) for j in LAGS]


def armse(ap):
    e = ((ap - Aw[:, C:]) ** 2).mean((0, 2, 3)).sqrt()
    return [round(e[j - 1].item(), 4) for j in LAGS]


out = dict(ckpt=os.path.basename(path), lags=LAGS)
last = Zw[:, C:C + 1, :4]; vel = last - Zw[:, C - 1:C, :4]
j = torch.arange(1, H + 1, device=dev)[None, :, None]
out["base_copy_last"] = prmse(last.expand(-1, H, -1))
out["base_const_vel"] = prmse(last + vel * j)
out["floor_pos_given_actions"] = [round(SIG_P * l ** 0.5, 4) for l in LAGS]
out["action_rms"] = round(Aw[:, C:].pow(2).mean().sqrt().item(), 4)
for name, args in dict(fd_1shot=(1, 0, 0, 1, 1), fd_16=(1, 0, 0, 1, 16), id_1shot=(0, 1, 1, 0, 1), id_16=(0, 1, 1, 0, 16),
                       joint_16=(1, 1, 0, 0, 16), obs_only_16=(1, 0, 0, 0, 16), pol_only_16=(0, 1, 0, 0, 16)).items():
    zp, ap = run(*args)
    r = {}
    if args[0]: r["pos_rmse"] = prmse(zp)
    if args[1]: r["act_rmse"] = armse(ap)
    if args[0] and args[1]:  # does the predicted trajectory follow from the predicted actions?
        integ = Zw[:, C:C + 1, :4] + ap.flatten(2).cumsum(1)
        e = ((zp[..., :4] - integ) ** 2).mean((0, 2)).sqrt()
        r["self_consistency_rmse"] = [round(e[l - 1].item(), 4) for l in LAGS]
        r["floor_consistency"] = 0.0
    out[name] = r
    print(name, r, flush=True)
print(json.dumps({k: v for k, v in out.items() if not isinstance(v, dict)}))
json.dump(out, open("runs/s0_wamcheck_" + os.path.basename(path).replace(".pt", ".json"), "w"), indent=1)
