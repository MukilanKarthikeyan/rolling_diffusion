"""Print Stage 0 results as markdown tables from runs/s0_eval.jsonl (mean over seeds)."""
import json, sys, collections
path = sys.argv[1] if len(sys.argv) > 1 else "runs/s0_eval.jsonl"
rows = [json.loads(l) for l in open(path)]
key = lambda r: (r["ckpt"].split("_s")[0] if "_s" in r["ckpt"] else r["ckpt"], r["arm"])
G = collections.defaultdict(list)
for r in rows:
    G[key(r) + (r["phi"], r["cond"])].append(r)
mean = lambda L, k: sum(r[k] for r in L) / len(L)
models = sorted({k[:2] for k in G})
phis = sorted({k[2] for k in G}); conds = []
for r in rows:
    if r["cond"] not in conds: conds.append(r["cond"])
print("## Success (both arms, %) by condition, averaged over phi\n")
print("| model | arm | NFE | " + " | ".join(conds) + " |\n|---|---|---|" + "---|" * len(conds))
for m in models:
    cells = []
    for c in conds:
        L = [r for p in phis for r in G.get(m + (p, c), [])]
        cells.append(f"{mean(L, 'succ_both'):.1f}" if L else "–")
    L = [r for k, v in G.items() if k[:2] == m for r in v]
    print(f"| {m[0]} | {m[1]} | {mean(L, 'nfe'):.0f} | " + " | ".join(cells) + " |")
print("\n## Nominal distribution metrics by phi (target: left 70%, agree 90%, TV <= 0.05, spurious switches <= 2%)\n")
print("| model | arm | phi | success | left L | left R | agree | TV | spurious sw % | n |\n|---|---|---|---|---|---|---|---|---|---|")
for m in models:
    for p in phis:
        L = G.get(m + (p, "nominal"), [])
        if L:
            print(f"| {m[0]} | {m[1]} | {p} | {mean(L,'succ_both'):.1f} | {mean(L,'left_L'):.1f} | {mean(L,'left_R'):.1f} | "
                  f"{mean(L,'agree'):.1f} | {mean(L,'tv'):.3f} | {mean(L,'spurious_switch'):.2f} | {sum(r['B'] for r in L)} |")
