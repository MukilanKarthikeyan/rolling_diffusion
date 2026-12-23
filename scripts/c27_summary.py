"""Summarise runs/c27/*.json by dataset family (markdown)."""
import json, glob, sys, numpy as np
rows = []
for f in sorted(glob.glob((sys.argv[1] if len(sys.argv) > 1 else "runs/c27") + "/*.json")):
    r = json.load(open(f))
    if "tasks" not in r: continue
    fam = ("MolmoAct2-YAM" if "Molmo" in f else "RSS2026 phase 1" if "phase1" in f else "RSS2026 phase 2" if "phase2" in f
           else "ALOHA sim" if "aloha_sim" in f else "ALOHA mobile" if "aloha_mobile" in f else "ALOHA static")
    for t in r["tasks"]:
        t.update(fam=fam, fps=r["fps"], lag=r["act_state_lag_med_s"]); rows.append(t)
med = lambda v: float(np.median(v)) if len(v) else float("nan")
print("| family | tasks | episodes | hours | closure offset >0.3 s in >=30% eps (tasks) | hold-and-act >=20% of time (tasks) | median both-arms-moving | half-life ratio >=2 (tasks, uncensored) | censored (tasks) | median local asymmetry | action-state lag (s) |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
tot = dict(strict=0, hold=0, hl=0, n=0, unc=0)
for fam in sorted(set(t["fam"] for t in rows)):
    T = [t for t in rows if t["fam"] == fam]
    cens = lambda t: t.get("half_life_L") is None or max(t["half_life_L"], t["half_life_R"]) >= 2 * max(t["lags_s"]) - 1e-6
    U = [t for t in T if "half_life_ratio" in t and t["half_life_ratio"] is not None and not cens(t)]
    a, b, c = sum(t["async_strict"] >= .3 for t in T), sum(t["hold_act"] >= .2 for t in T), sum(t["half_life_ratio"] >= 2 for t in U)
    tot["strict"] += a; tot["hold"] += b; tot["hl"] += c; tot["n"] += len(T); tot["unc"] += len(U)
    print(f"| {fam} | {len(T)} | {sum(t['n_eps'] for t in T)} | {sum(t['n_eps'] * t['dur_s'] for t in T) / 3600:.0f} | {a} | {b} | "
          f"{med([t['both_moving'] for t in T]):.2f} | {c} of {len(U)} | {len(T) - len(U)} | "
          f"{med([t['local_asym_frac'] for t in T if t.get('local_asym_frac') is not None]):.2f} | {med([t['lag'] for t in T if t['lag'] is not None]):.2f} |")
print(f"\nTotals: {tot['n']} tasks; closure-offset criterion met on {tot['strict']}; hold-and-act >=20% on {tot['hold']}; "
      f"half-life ratio >=2 on {tot['hl']} of {tot['unc']} uncensored.")
U = [t for t in rows if t.get("half_life_ratio") is not None]
print("half-life (s), uncensored tasks, median L/R:", med([t["half_life_L"] for t in U]), med([t["half_life_R"] for t in U]),
      "| ratio quartiles:", np.round(np.percentile([t["half_life_ratio"] for t in U], [25, 50, 75, 90]), 2).tolist())
