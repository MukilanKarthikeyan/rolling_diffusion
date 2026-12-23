"""Generate scripted ALOHA-sim demonstrations (state only) in parallel. Run with .venv311."""
import argparse, os, sys, time, numpy as np
from multiprocessing import Pool
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_envs = None
def work(seed):
    global _envs
    from rw import aloha
    if _envs is None:
        _envs = (aloha.make_env(ARGS.task, True), aloha.make_env(ARGS.task, False))
    return aloha.scripted_episode(seed, ARGS.task, envs=_envs)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="transfer_cube"); p.add_argument("--n", type=int, default=24)
    p.add_argument("--procs", type=int, default=12); p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--out", default=None)
    ARGS = p.parse_args()
    t0 = time.time()
    with Pool(ARGS.procs) as pool:
        eps = pool.map(work, range(ARGS.seed0, ARGS.seed0 + ARGS.n))
    ok = np.array([e["success"] for e in eps]); mode = np.array([e["mode"] for e in eps])
    print(f"{ARGS.n} episodes in {time.time() - t0:.0f}s; success {ok.mean():.3f} (mode0 {ok[mode == 0].mean():.3f}, "
          f"mode1 {ok[mode == 1].mean():.3f}); P(mode1) {mode.mean():.3f}; max reward hist {np.bincount([int(e['reward'].max()) for e in eps], minlength=5)}")
    if ARGS.out:
        np.savez_compressed(ARGS.out, **{k: np.stack([e[k] for e in eps]) for k in ("qpos", "action", "env_state", "reward")},
                            mode=mode, success=ok)
        print("saved", ARGS.out)
else:
    class ARGS: task = "transfer_cube"
