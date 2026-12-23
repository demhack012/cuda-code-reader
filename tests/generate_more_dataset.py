"""Corpora for the types only Zint can draw. Same drawing code and file layout as the other generators.
usage: generate_more_dataset.py --out data/x --seed 21 --kinds code93,codabar"""
import argparse, os, time
from multiprocessing import Pool
import numpy as np
import generate_24mp_dataset as g
import zint_ref as z

DIG, AN = "0123456789", "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"

def bars(sym, data, want=None, h=(25, 50), **kw):
    """One-row symbol, `h` modules high."""
    def draw(rng):
        t = data(rng); m, _ = z.encode(sym, t, **kw)
        return np.repeat(m[:1], int(rng.integers(*h)), 0), (want(t) if want else t).encode("latin-1"), False
    return draw

T = lambda rng, a, b, cs: g.rtext(rng, int(rng.integers(a, b)), cs)
# name: (draw(rng) -> module matrix, payload bytes, gs1 flag; quiet zone; largest module size)
KINDS = {
    "code93": (bars(25, lambda r: T(r, 4, 16, AN + "-. $/+%")), 10, 4.5),
    "codabar": (bars(18, lambda r: T(r, 1, 2, "ABCD") + T(r, 5, 16, DIG + "-$:/.+") + T(r, 1, 2, "ABCD")), 10, 4.5),
}
base_symbol = g.make_symbol
def make_symbol(rng, size):
    if not isinstance(size, str): return base_symbol(rng, size)
    for _ in range(50):
        try: return KINDS[size][0](rng)
        except ValueError as e: last = e
    raise last

def job(a):
    g.make_symbol = make_symbol
    while True:
        try: return g.build_frame(a)
        except RuntimeError as e:
            if "does not fit" not in str(e): raise
            for c in a[5]["codes"]: c["px"] *= .85

def plan(rng, kinds):
    J = []; U = rng.uniform
    for k in kinds:
        q, top = KINDS[k][1:]; s = lambda px, **kw: dict(size=k, px=min(px, top), quiet=float(q), **kw)
        lo = 2.0 if q >= 5 else 2.5                              # linear types from 2 px, matrix types from 2.5 px
        for px in (lo, 2.5, 3, 4, 6, 9):
            for _ in range(2): J.append((k, "size", dict(codes=[s(px) for _ in range(4 if px < 4 else 2)])))
        for _ in range(5): J.append((k, "rotation", dict(codes=[s(U(2.8, 5)) for _ in range(4)])))
        for t in (10, 20):
            for _ in range(3): J.append((k, "tilt", dict(codes=[s(U(3.2, 5), tilt=t) for _ in range(3)])))
        S = lambda **kw: [s(U(3.5, 5.5), **kw) for _ in range(3)]
        for name, f in (("blur", dict(blur=1.0)), ("motion", dict(motion=3)), ("noise", dict(noise=20)), ("illum", dict(illum="linear")), ("shadow", dict(shadow=.5)), ("glare", dict(glare=True))):
            for _ in range(2): J.append((k, "stress", dict(codes=S(), **f)))
        for kw in (dict(contrast=50), dict(inverse=True), dict(gain=.18), dict(gain=-.15)):
            for _ in range(2): J.append((k, "stress", dict(codes=S(**kw), **(dict(bg=200.) if "inverse" in kw else {}))))
    return J

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--kinds", default=",".join(KINDS)); ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args(); t0 = time.time(); os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)
    jobs = [(a.out, i, a.seed, *j) for i, j in enumerate(plan(np.random.default_rng(a.seed), a.kinds.split(",")))]
    # categories get the kind's name, because the benchmark groups by category
    jobs = [(o, i, s, k, f"{k}_{c}", f) for o, i, s, k, c, f in jobs]
    with Pool(a.jobs) as p: res = p.map(job, jobs, chunksize=2)
    with open(os.path.join(a.out, "manifest.tsv"), "w", newline="\n") as fo:
        for r in res:
            fo.write("\t".join(["F", r["file"], str(r["width"]), str(r["height"]), r["suite"], r["category"], str(len(r["codes"]))]) + "\n")
            for c in r["codes"]: fo.write("\t".join(["C", c["hex"], str(int(c["gs1"])), str(c["rows"]), str(c["cols"]), f"{c['px']:.3f}"] + [f"{v:.2f}" for p in c["quad"] for v in p]) + "\n")
    print(f"{len(res)} frames, {sum(len(r['codes']) for r in res)} codes, {time.time() - t0:.1f}s")
