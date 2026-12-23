"""Stage 0.5 / C27: does public bimanual data contain asynchronous commitment?  (offline, parquet only)

For every LeRobot-format dataset root (a directory with meta/info.json and data/**.parquet) under the
given paths, per task:
  audit      : fps vs timestamps, NaNs, episode lengths, action-vs-state lag (is the action a real command?)
  events     : per-arm gripper closure onsets (hysteresis on the per-episode-normalised gripper command),
               offset between the arms' first closures; per-arm motion onsets, one-arm-moving time, and
               hold_act = share of time one gripper is closed while the other arm moves
  innovation : ridge predictor of each arm's action at lag j from (state_t, action_{t-1}); normalised
               residual R(j) per arm; half-life = lag where R reaches 0.5; plus the fraction of time
               the two arms' local 0.5 s residuals differ by more than 2x
C27 pass: closure offsets > 0.3 s in >= 30% of episodes on >= 20 tasks AND per-arm half-lives differ >= 2x.
"""
import argparse, glob, json, os, sys
import numpy as np
import pyarrow.parquet as pq

CHUNK_S = 0.3
LAGS_S = [1 / 30, 2 / 30, 4 / 30, 8 / 30, 16 / 30, 1.0, 2.0, 4.0, 8.0]


def col(t, name):
    c = t.column(name).combine_chunks()
    v = c.flatten().to_numpy(zero_copy_only=False)
    return v.reshape(len(c), -1).astype(np.float32)


def flat_names(n):
    if n is None: return []
    if isinstance(n, dict): return [x for v in n.values() for x in flat_names(v)]
    if isinstance(n, (list, tuple)): return [x for v in n for x in flat_names(v)]
    return [str(n)]


def crossings(g, lo=0.35, hi=0.65):
    """Close onsets (down through lo after being above hi) and open onsets, on g in [0,1], 1 = open."""
    state = np.zeros(len(g), np.int8)
    state[g > hi] = 1
    state[g < lo] = -1
    idx = np.nonzero(state)[0]
    if len(idx) == 0: return [], []
    s = state[idx]
    ch = np.nonzero(np.diff(s))[0] + 1
    closes = [int(idx[i]) for i in ch if s[i] == -1]
    opens = [int(idx[i]) for i in ch if s[i] == 1]
    if s[0] == -1 and idx[0] > 0 and g[0] > 0.5:  # started open-ish, closed without ever exceeding hi
        closes = [int(idx[0])] + closes
    return closes, opens


def smooth(x, k):
    k = max(1, int(k))
    return np.convolve(x, np.ones(k) / k, mode="same")


def analyse_root(root, max_reg_eps=150, seed=0):
    info = json.load(open(os.path.join(root, "meta", "info.json")))
    fps = float(info.get("fps", 30))
    names = flat_names(info.get("features", {}).get("action", {}).get("names"))
    files = sorted(glob.glob(os.path.join(root, "data", "**", "*.parquet"), recursive=True))
    if not files: return None
    t0 = pq.read_table(files[0], columns=["action"])
    D = col(t0, "action").shape[1]
    grip = [i for i, n in enumerate(names) if "grip" in n.lower()] if len(names) == D else []
    if len(grip) != 2:
        if D != 14:
            return dict(root=root, skipped=f"action dim {D}, gripper dims not identifiable", names=names[:20])
        grip = [6, 13]
    half = D // 2
    arms = [[i for i in range(0, half) if i not in grip], [i for i in range(half, D) if i not in grip]]
    # pass 1: global gripper range (1st-99th pct) from a sample of files
    rng = np.random.default_rng(seed)
    samp = [files[i] for i in rng.choice(len(files), min(len(files), 40), replace=False)]
    G = np.concatenate([col(pq.read_table(f, columns=["action"]), "action")[:, grip] for f in samp])
    glo, ghi = np.percentile(G, 1, axis=0), np.percentile(G, 99, axis=0)
    eps_rows, reg, n_nan, dt_bad = [], {}, 0, 0
    for f in files:
        t = pq.read_table(f, columns=["action", "observation.state", "episode_index", "task_index", "timestamp"])
        A, S = col(t, "action"), col(t, "observation.state")
        ep = t.column("episode_index").to_numpy()
        task = t.column("task_index").to_numpy()
        ts = t.column("timestamp").to_numpy()
        cuts = np.nonzero(np.diff(ep))[0] + 1
        for a, s, e, k, tt in zip(np.split(A, cuts), np.split(S, cuts), np.split(ep, cuts), np.split(task, cuts), np.split(ts, cuts)):
            T = len(a)
            if T < 2 * fps: continue
            bad = not (np.isfinite(a).all() and np.isfinite(s).all())
            n_nan += bad
            if bad: continue
            d = np.diff(tt)
            dt_bad += bool((d <= 0).any() or abs(np.median(d) - 1 / fps) > 0.2 / fps)
            row = dict(ep=int(e[0]), task=int(k[0]), T=T)
            # gripper closure events (command), per-episode normalisation when the gripper moves enough
            first_close, closed = [], []
            for m in range(2):
                g = a[:, grip[m]]
                r = g.max() - g.min()
                if r < 0.25 * (ghi[m] - glo[m] + 1e-9):
                    first_close.append(None); closed.append(np.zeros(T - 1, bool)); row[f"n_close{m}"] = 0; continue
                gn = (g - g.min()) / r
                if np.median(gn[: max(2, int(0.3 * fps))]) < 0.5: gn = 1 - gn   # episode starts open by convention
                cl, op = crossings(smooth(gn, 3))
                closed.append(gn[1:] < 0.5)
                row[f"n_close{m}"] = len(cl)
                first_close.append(cl[0] / fps if cl else None)
            row["tc0"], row["tc1"] = first_close
            # arm motion from measured joint velocities
            mov = []
            for m in range(2):
                sp = np.linalg.norm(np.diff(s[:, arms[m]], axis=0), axis=1) * fps
                mov.append(smooth(sp, 0.2 * fps) > 0.05)
            mov = np.array(mov)
            on = [int(np.argmax(mm)) / fps if mm.any() else None for mm in mov]
            row["tm0"], row["tm1"] = on
            row["one_arm"] = float((mov[0] ^ mov[1]).mean()); row["both_arm"] = float((mov[0] & mov[1]).mean())
            # one arm holds (gripper closed) while the other arm moves: the hold-and-act structure C18 needs
            row["hold_act"] = float(((closed[0] & mov[1]) | (closed[1] & mov[0])).mean())
            # action-vs-state lag: argmax cross-correlation of command and measured joint velocity (arm dims)
            if len(eps_rows) % 20 == 0 and a.shape[1] == s.shape[1]:
                da, ds = np.diff(a[:, arms[0] + arms[1]], axis=0), np.diff(s[:, arms[0] + arms[1]], axis=0)
                lags = range(-5, int(0.5 * fps))
                cc = [np.mean(da[max(0, -L): len(da) - max(0, L)] * ds[max(0, L): len(ds) - max(0, -L)]) for L in lags]
                row["act_state_lag_s"] = float(list(lags)[int(np.argmax(cc))] / fps)
                row["act_eq_state_next"] = float(np.abs(a[:-1] - s[1:]).mean() / (np.abs(a).mean() + 1e-9))
            eps_rows.append(row)
            lst = reg.setdefault(int(k[0]), [])
            if len(lst) < max_reg_eps: lst.append((a, s))
    # ---- per task ----
    tasks = {}
    try:
        import pandas as pd
        tp = os.path.join(root, "meta", "tasks.parquet")
        if os.path.exists(tp):
            df = pd.read_parquet(tp).reset_index()
            c = [c for c in df.columns if c != "task_index"][0]
            tasks = {int(r["task_index"]): str(r[c]) for _, r in df.iterrows()}
        elif os.path.exists(os.path.join(root, "meta", "tasks.jsonl")):
            for line in open(os.path.join(root, "meta", "tasks.jsonl")):
                j = json.loads(line); tasks[int(j["task_index"])] = j["task"]
    except Exception as ex:
        print("  (task names unavailable:", ex, ")")
    out_tasks = []
    lag_steps = sorted(set(max(1, round(L * fps)) for L in LAGS_S))
    for k in sorted(set(r["task"] for r in eps_rows)):
        R = [r for r in eps_rows if r["task"] == k]
        n = len(R)
        both = [r for r in R if r["tc0"] is not None and r["tc1"] is not None]
        one = [r for r in R if (r["tc0"] is None) != (r["tc1"] is None)]
        off = np.array([abs(r["tc0"] - r["tc1"]) for r in both]) if both else np.zeros(0)
        strict = float((off > CHUNK_S).sum() / n)
        mo = np.array([abs(r["tm0"] - r["tm1"]) for r in R if r["tm0"] is not None and r["tm1"] is not None])
        tr = dict(task=k, name=tasks.get(k, "")[:80], n_eps=n, dur_s=float(np.median([r["T"] for r in R]) / fps),
                  both_close=len(both) / n, one_arm_close=len(one) / n, no_close=1 - (len(both) + len(one)) / n,
                  async_strict=strict, async_incl=strict + len(one) / n,
                  close_offset_med_s=float(np.median(off)) if len(off) else None,
                  motion_offset_gt_chunk=float((mo > CHUNK_S).mean()) if len(mo) else None,
                  one_arm_moving=float(np.mean([r["one_arm"] for r in R])), both_moving=float(np.mean([r["both_arm"] for r in R])),
                  hold_act=float(np.mean([r["hold_act"] for r in R])))
        # innovation curves (ridge, per arm), train/test split by episode
        E = reg.get(k, [])
        if len(E) >= 10:
            ntr = int(0.8 * len(E))
            curves, local, used = [], None, []
            for j in lag_steps:
                def xy(eps):
                    X = [np.concatenate([s[1:-j], a[:-j - 1]], 1) for a, s in eps if len(a) > j + 2]
                    Y = [a[1 + j:] for a, s in eps if len(a) > j + 2]
                    return X, Y
                Xtr, Ytr = xy(E[:ntr]); Xte, Yte = xy(E[ntr:])
                if len(Xtr) < 5 or len(Xte) < 2: continue   # episodes shorter than this lag
                used.append(j)
                X, Y = np.concatenate(Xtr), np.concatenate(Ytr)
                mu, sd = X.mean(0), X.std(0) + 1e-6
                ym, ys = Y.mean(0), Y.std(0)
                Xn = np.concatenate([(X - mu) / sd, np.ones((len(X), 1), np.float32)], 1).astype(np.float64)
                Wt = np.linalg.solve(Xn.T @ Xn + 1e-3 * len(Xn) * np.eye(Xn.shape[1]), Xn.T @ (Y - ym))
                res = []
                for xe, ye in zip(Xte, Yte):
                    xn = np.concatenate([(xe - mu) / sd, np.ones((len(xe), 1), np.float32)], 1)
                    res.append(((xn @ Wt + ym - ye) / (ys + 1e-6)) ** 2)   # normalised squared residual per dim
                Rall = np.concatenate(res)
                curves.append([float(Rall[:, arms[m]][:, ys[arms[m]] > 1e-4].mean()) if (ys[arms[m]] > 1e-4).any() else None for m in range(2)])
                if j == max(1, round(0.5 * fps)) or (local is None and j >= 0.5 * fps):
                    asym = []
                    for r_ in res:
                        e0, e1 = (smooth(r_[:, arms[m]].mean(1), 0.5 * fps) for m in range(2))
                        act = np.maximum(e0, e1) > 0.1
                        asym.append(((np.maximum(e0, e1) > 2 * np.minimum(e0, e1)) & act).mean())
                    local = float(np.mean(asym))
            hl = []
            for m in range(2):
                c = [cv[m] for cv in curves]
                if not c or any(v is None for v in c): hl.append(None); continue
                c = np.array(c); lg = np.array(used) / fps
                i = np.nonzero(c >= 0.5)[0]
                if len(i) == 0: hl.append(float(lg[-1]) * 2)        # never reaches 0.5 within the longest lag (censored)
                elif i[0] == 0: hl.append(float(lg[0]))
                else:
                    i = i[0]; w = (0.5 - c[i - 1]) / (c[i] - c[i - 1] + 1e-12)
                    hl.append(float(np.exp(np.log(lg[i - 1]) + w * (np.log(lg[i]) - np.log(lg[i - 1])))))
            tr.update(lags_s=[j / fps for j in used], resid_L=[cv[0] for cv in curves], resid_R=[cv[1] for cv in curves],
                      half_life_L=hl[0], half_life_R=hl[1],
                      half_life_ratio=(max(hl) / max(min(hl), 1e-6)) if None not in hl else None, local_asym_frac=local)
        out_tasks.append(tr)
    lagv = [r["act_state_lag_s"] for r in eps_rows if "act_state_lag_s" in r]
    eqv = [r["act_eq_state_next"] for r in eps_rows if "act_eq_state_next" in r]
    return dict(root=root, fps=fps, robot=info.get("robot_type"), action_dim=D, gripper_dims=grip, n_files=len(files),
                n_eps=len(eps_rows), n_nan_eps=int(n_nan), n_bad_dt_eps=int(dt_bad), hours=float(sum(r["T"] for r in eps_rows) / fps / 3600),
                act_state_lag_med_s=float(np.median(lagv)) if lagv else None,
                act_minus_next_state_rel=float(np.median(eqv)) if eqv else None, tasks=out_tasks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+")
    p.add_argument("--out", default="runs/c27")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    roots = sorted({os.path.dirname(os.path.dirname(f)) for pth in a.paths
                    for f in glob.glob(os.path.join(pth, "**", "meta", "info.json"), recursive=True)})
    for root in roots:
        slug = root.split("/hf/")[-1].replace("/", "__")
        dst = os.path.join(a.out, slug + ".json")
        if os.path.exists(dst): continue
        try:
            r = analyse_root(root)
        except Exception as ex:
            import traceback; traceback.print_exc()
            r = dict(root=root, error=str(ex)[:300])
        if r is None: continue
        json.dump(r, open(dst, "w"), indent=1)
        if "tasks" in r:
            T = r["tasks"]
            print(f"{slug}: {r['n_eps']} eps, {r['hours']:.1f} h, {len(T)} tasks, fps {r['fps']}, lag {r['act_state_lag_med_s']}, "
                  f"async_strict>=30%: {sum(t['async_strict'] >= 0.3 for t in T)}/{len(T)} tasks, "
                  f"half-life ratio>=2: {sum((t.get('half_life_ratio') or 0) >= 2 for t in T)}/{sum('half_life_ratio' in t for t in T)}", flush=True)
        else:
            print(slug, {k: v for k, v in r.items() if k != "root"}, flush=True)
