"""C25: latency of encoder + one denoiser call on the Jetson Thor, random weights, batch 1.

Grid: denoiser {20M,100M,300M} x tokens {64,128,256} x read-only context cache {off,on}
      encoder ViT {T,S,B,L} x views {1,2,3}; precision fp16 (and fp32 reference); eager vs compiled
      (torch.compile mode=reduce-overhead uses CUDA graphs).
Reports p50/p99/max latency in ms over N timed iterations and mean board power from nvidia-smi.
Run on an otherwise idle GPU.
"""
import argparse, json, subprocess, time, threading, torch, torch.nn as nn, torch.nn.functional as F

dev = "cuda"


class Block(nn.Module):
    def __init__(s, d, nh):
        super().__init__()
        s.nh, s.n1, s.n2 = nh, nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(s, x, n_ctx: int = 0, cache=None):
        """n_ctx > 0: the first n_ctx tokens are a read-only context whose keys/values are cached;
        only the remaining tokens are queries."""
        B, N, D = x.shape
        h = s.n1(x)
        q, k, v = s.qkv(h).view(B, N, 3, s.nh, D // s.nh).permute(2, 0, 3, 1, 4)
        if cache is not None:
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
        x = x + s.proj(a)
        return x + s.mlp(s.n2(x))


class Denoiser(nn.Module):
    def __init__(s, d, L, nh, n_ctx=0):
        super().__init__()
        s.blocks = nn.ModuleList([Block(d, nh) for _ in range(L)])
        s.inp, s.out, s.n_ctx, s.nh, s.d = nn.Linear(32, d), nn.Linear(d, 32), n_ctx, nh, d

    def forward(s, x, cache=None):
        x = s.inp(x)
        for i, b in enumerate(s.blocks):
            x = b(x, cache=None if cache is None else (cache[0][i], cache[1][i]))
        return s.out(x)


class ViT(nn.Module):
    def __init__(s, d, L, nh, patch=16):
        super().__init__()
        s.pe = nn.Conv2d(3, d, patch, patch)
        s.blocks = nn.ModuleList([Block(d, nh) for _ in range(L)])

    def forward(s, img):
        x = s.pe(img).flatten(2).transpose(1, 2)
        for b in s.blocks:
            x = b(x)
        return x.mean(1)


DEN = {"20M": (384, 12, 6), "100M": (768, 14, 12), "300M": (1024, 24, 16)}
VIT = {"T": (192, 12, 3), "S": (384, 12, 6), "B": (768, 12, 12), "L": (1024, 24, 16)}


class Power:
    def __enter__(s):
        s.v, s.run = [], True
        def loop():
            while s.run:
                try:
                    o = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                                       capture_output=True, text=True, timeout=2).stdout
                    s.v.append(float(o.strip().split()[0]))
                except Exception:
                    pass
                time.sleep(0.2)
        s.th = threading.Thread(target=loop, daemon=True); s.th.start(); return s

    def __exit__(s, *a):
        s.run = False; s.th.join()
        s.mean = sum(s.v) / len(s.v) if s.v else float("nan")


def timeit(fn, n, warm=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    with Power() as pw:
        for _ in range(n):
            t = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append((time.perf_counter() - t) * 1e3)
    ts = torch.tensor(ts)
    return dict(p50=ts.median().item(), p99=ts.quantile(0.99).item(), max=ts.max().item(),
                jitter=(ts.quantile(0.99) - ts.median()).item(), gpu_w=pw.mean)


def build(mod, dtype, compiled):
    mod = mod.to(dev).eval().to(dtype)
    return torch.compile(mod, mode="reduce-overhead") if compiled else mod


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--out", default="runs/thor_profile.jsonl")
    p.add_argument("--compiled", default="0,1")
    p.add_argument("--dtypes", default="fp16")
    p.add_argument("--only", default="den,enc,pipe")
    a = p.parse_args()
    DT = {"fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}

    def emit(**r):
        print(json.dumps(r), flush=True)
        open(a.out, "a").write(json.dumps(r) + "\n")

    with torch.inference_mode():
        for dn in a.dtypes.split(","):
            dt = DT[dn]
            for comp in map(int, a.compiled.split(",")):
                if "den" in a.only:
                    for name, (d, L, nh) in DEN.items():
                        m = build(Denoiser(d, L, nh), dt, comp)
                        for ntok in (64, 128, 256):
                            for ctx in (0, 1):
                                nq = ntok // 2 if ctx else ntok  # read-only cached context = half the tokens
                                x = torch.randn(1, nq, 32, device=dev, dtype=dt)
                                cache = None
                                if ctx:
                                    shp = (L, 1, nh, ntok - nq, d // nh)
                                    cache = (torch.randn(shp, device=dev, dtype=dt), torch.randn(shp, device=dev, dtype=dt))
                                try:
                                    r = timeit(lambda: m(x, cache), a.n)
                                except Exception as e:
                                    r = dict(error=str(e)[:200])
                                emit(kind="denoiser", model=name, tokens=ntok, ctx_cache=ctx, dtype=dn, compiled=comp, **r)
                        del m; torch.cuda.empty_cache()
                if "enc" in a.only:
                    for name, (d, L, nh) in VIT.items():
                        m = build(ViT(d, L, nh), dt, comp)
                        for views in (1, 2, 3):
                            for res in (224, 256):
                                img = torch.randn(views, 3, res, res, device=dev, dtype=dt)
                                try:
                                    r = timeit(lambda: m(img), a.n)
                                except Exception as e:
                                    r = dict(error=str(e)[:200])
                                emit(kind="encoder", model="ViT-" + name, views=views, res=res, dtype=dn, compiled=comp, **r)
                        del m; torch.cuda.empty_cache()
                if "pipe" in a.only:  # camera-to-command: encode 3 views then one denoiser call
                    for en, dn_ in (("L", "20M"), ("L", "100M"), ("L", "300M"), ("B", "100M"), ("S", "20M")):
                        e = build(ViT(*VIT[en]), dt, comp); m = build(Denoiser(*DEN[dn_]), dt, comp)
                        for views in (1, 3):
                            img = torch.randn(views, 3, 224, 224, device=dev, dtype=dt)
                            x = torch.randn(1, 128, 32, device=dev, dtype=dt)
                            def f():
                                e(img); m(x)
                            try:
                                r = timeit(f, a.n)
                            except Exception as ex:
                                r = dict(error=str(ex)[:200])
                            emit(kind="pipeline", encoder="ViT-" + en, denoiser=dn_, views=views, tokens=128, dtype=dn, compiled=comp, **r)
                        del e, m; torch.cuda.empty_cache()
