"""Corpus for QR and linear barcodes (plus DataMatrix in mixed frames). Same drawing code, file layout and
independent zxing-cpp/zint writer as generate_24mp_dataset.py; a symbol is chosen by (kind, option) instead of size.
usage: generate_multi_dataset.py --out data/mdev --seed 11"""
import argparse, json, math, os, time
from multiprocessing import Pool
import numpy as np
import zxingcpp
import generate_24mp_dataset as g

F = zxingcpp.BarcodeFormat
DIG, AN = "0123456789", "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789-. "
LINEAR = ["c128", "gs1_128", "ean13", "ean8", "upca", "upce", "c39", "itf"]
base_symbol = g.make_symbol


def content(rng, kind, opt):
    t = lambda n, cs=DIG: g.rtext(rng, int(n), cs)
    gs1 = lambda: "[01]" + g.gtin14(rng) + "[17]" + f"{rng.integers(26, 40):02d}{rng.integers(1, 13):02d}{rng.integers(1, 29):02d}" + "[10]" + t(rng.integers(3, 9), g.CS)
    if kind == "c128": return t(rng.integers(4, 19), g.CS + g.CS.lower() + "-/"), F.Code128, {}
    if kind == "gs1_128": return gs1(), F.Code128, {"gs1": True}
    if kind == "ean13": return str(rng.integers(1, 10)) + t(11), F.EAN13, {}
    if kind == "ean8": return t(7), F.EAN8, {}
    if kind == "upca": return t(11), F.UPCA, {}
    if kind == "upce": return "0" + t(6), F.UPCE, {}
    if kind == "c39": return t(rng.integers(4, 13), AN).strip() or "A1B2", F.Code39, {}
    if kind == "itf": return t(2 * rng.integers(3, 9)), F.ITF, {}
    if kind == "qr_gs1": return gs1() + "[21]" + t(6), F.QRCode, {"gs1": True}
    n, ec = opt if opt else (rng.integers(5, 90), "LMQH"[rng.integers(4)])
    cs = [DIG, g.CS + " $%*+-./:", g.CS + g.CS.lower() + ".,:;/?=&-_"][rng.integers(3)]
    return t(n, cs), F.QRCode, {"ec_level": ec}


def make_symbol(rng, size):
    if not isinstance(size, tuple): return base_symbol(rng, size)
    kind, opt = size
    for _ in range(50):
        txt, fmt, kw = content(rng, kind, opt)
        try: b = zxingcpp.create_barcode(txt, fmt, **kw)
        except Exception: continue
        m = (np.array(b.to_image(scale=1, add_quiet_zones=False)) == 0).astype(np.uint8)
        if kind in LINEAR: m = np.repeat(m[:1], int(rng.integers(25, 50)), 0)   # plain bars, no text or long guards
        return m, bytes(b.bytes), "gs1" in kind
    raise RuntimeError(f"no symbol for {size}")


def job(a):
    g.make_symbol = make_symbol
    while True:
        try: return g.build_frame(a)
        except RuntimeError as e:  # long codes at large scales: draw them smaller
            if "does not fit" not in str(e): raise
            for c in a[5]["codes"]: c["px"] *= .85


def plan(rng):
    J = []
    lin = lambda k, px, **kw: dict(size=(k, None), px=px, quiet=10.0, **kw)
    qr = lambda px, opt=None, k="qr", **kw: dict(size=(k, opt), px=px, quiet=4.0, **kw)
    U = rng.uniform
    pick = lambda: LINEAR[rng.integers(8)]
    # QR: capacity steps cover small to large versions
    for n, ec, lo, hi in [(8, "M", 3, 8), (25, "Q", 3, 8), (60, "L", 3, 7), (100, "H", 3, 6), (180, "M", 3, 5), (300, "Q", 3, 4), (500, "L", 3, 4), (900, "M", 3, 4), (1500, "L", 3, 3.3)]:
        for _ in range(4): J.append(("qr", "qr_size", dict(codes=[qr(U(lo, hi), (n, ec)) for _ in range(3 if n < 200 else 1)])))
    for px in (2.5, 3, 4, 6, 10, 16): 
        for _ in range(3): J.append(("qr", f"qr_{px}px", dict(codes=[qr(px) for _ in range(4 if px < 8 else 1)])))
    for _ in range(10): J.append(("qr", "qr_rotation", dict(codes=[qr(U(3.5, 8)) for _ in range(5)])))
    for t in (10, 20, 30):
        for _ in range(5): J.append(("qr", f"qr_tilt{t}", dict(codes=[qr(U(4.5, 8), tilt=t) for _ in range(4)])))
    for _ in range(4): J.append(("qr", "qr_gs1", dict(codes=[qr(U(3, 7), k="qr_gs1") for _ in range(4)])))
    for _ in range(3): J.append(("qr", "qr_mirror", dict(codes=[qr(U(4, 7), mirror=True) for _ in range(3)])))
    for k in LINEAR:
        for px in (2, 2.5, 3, 4, 6):
            for _ in range(2): J.append(("linear", f"{k}", dict(codes=[lin(k, px if px < 6 or k not in ("gs1_128", "c128", "c39") else 4.5) for _ in range(4 if px < 4 else 2)])))
    for a in (0, 15, 30, 45, 60, 90, 180, 270):
        J.append(("linear", "lin_rotation", dict(codes=[lin(pick(), U(2.5, 4), rot=a) for _ in range(5)])))
    for t in (10, 20, 30):
        for _ in range(4): J.append(("linear", f"lin_tilt{t}", dict(codes=[lin(pick(), U(2.5, 4), tilt=t) for _ in range(4)])))
    small = lambda k: qr(U(3, 5), (int(rng.integers(5, 40)), "M")) if k == 0 else lin(pick(), U(2.2, 3)) if k == 1 else dict(size=int(rng.choice([4, 5, 6, 7, 8])), px=U(3.5, 6))
    for n in (1, 2, 5, 10, 20):
        for _ in range(4): J.append(("mixed", f"multi_{n}", dict(codes=[small(int(rng.integers(3))) for _ in range(n)])))
    S = lambda **kw: [qr(U(5, 8), (int(rng.integers(5, 80)), "LMQH"[rng.integers(4)]), **kw) for _ in range(2)] + [lin(pick(), U(3, 4.5), **kw) for _ in range(4)]
    st = lambda cat, reps, **f: [J.append(("mstress", cat, {k: (v() if callable(v) else v) for k, v in f.items()})) for _ in range(reps)]
    for b in (.6, 1.0, 1.5): st(f"blur_{b}", 4, blur=b, codes=S)
    for b in (3, 5): st(f"motion_{b}", 4, motion=b, codes=S)
    for b in (10, 20, 30): st(f"noise_{b}", 4, noise=b, codes=S)
    for c in (30, 60): st(f"contrast_{c}", 4, codes=lambda: S(contrast=c), noise=3)
    st("illum", 4, illum="linear", codes=S); st("shadow", 4, shadow=lambda: U(.35, .6), codes=S); st("glare", 4, glare=True, codes=S)
    st("inverse", 4, bg=lambda: U(170, 220), codes=lambda: S(inverse=True))
    st("gain", 4, codes=lambda: S(gain=float(U(.1, .25)))); st("loss", 4, codes=lambda: S(gain=-float(U(.1, .2))))
    for kind, n in (("blank", 2), ("noise", 3), ("blobnoise", 5), ("text", 12), ("checker", 8), ("packaging", 8), ("aztecpdf", 8)):
        for _ in range(n): J.append(("neg", "neg_" + kind, dict(neg=kind, exact=kind == "noise")))
    return J


base_negative = g.negative
def negative(rng, W, H, kind):
    if kind != "aztecpdf": return base_negative(rng, W, H, kind)
    return g.add_other(rng, g.add_other(rng, np.full((H, W), 225, np.float32), "aztec", 12), "pdf", 10)
g.negative = negative

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=11); ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args(); t0 = time.time()
    os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)
    jobs = [(a.out, i, a.seed, *j) for i, j in enumerate(plan(np.random.default_rng(a.seed)))]
    with Pool(a.jobs) as p: res = p.map(job, jobs, chunksize=2)
    with open(os.path.join(a.out, "manifest.tsv"), "w", newline="\n") as fo:
        for r in res:
            fo.write("\t".join(["F", r["file"], str(r["width"]), str(r["height"]), r["suite"], r["category"], str(len(r["codes"]))]) + "\n")
            for c in r["codes"]:
                fo.write("\t".join(["C", c["hex"], str(int(c["gs1"])), str(c["rows"]), str(c["cols"]), f"{c['px']:.3f}"] + [f"{v:.2f}" for p in c["quad"] for v in p]) + "\n")
    print(f"{len(res)} frames, {sum(len(r['codes']) for r in res)} codes, {time.time() - t0:.1f}s")
