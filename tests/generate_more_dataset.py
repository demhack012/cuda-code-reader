"""Corpora for the types only Zint can draw. Same drawing code and file layout as the other generators.
usage: generate_more_dataset.py --out data/x --seed 21 --kinds code93,codabar"""
import argparse, os, time
from multiprocessing import Pool
import cv2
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

def luhn(s):
    t = sum(q - 9 if q > 9 else q for q in (int(c) * (1 if i & 1 else 2) for i, c in enumerate(reversed(s)))); return s + str(-t % 10)
def c11(s):
    for wrap in (10, 9): s += "0123456789-"[sum((10 if c == "-" else int(c)) * (i % wrap + 1) for i, c in enumerate(reversed(s))) % 11]
    return s
def addon(rng):
    """EAN/UPC with two or five more digits; the benchmark writes them after a space."""
    s, n = [(15, 12), (34, 11), (10, 7)][rng.integers(3)]; t, a = g.rtext(rng, n, DIG), g.rtext(rng, int(rng.choice([2, 5])), DIG)
    m, _ = z.encode(s, t + "+" + a); k = sum(int(c) * (3 if i % 2 == 0 else 1) for i, c in enumerate(reversed(t)))
    full = ("0" if s == 34 else "") + t + str(-k % 10)
    return np.repeat(m[:1], int(rng.integers(25, 50)), 0), (full + " " + a).encode(), False
def rows(m, h, free):
    """Rows of a stacked symbol drawn with their heights in modules; `free` for rows without a fixed height."""
    return np.concatenate([np.repeat(r[None], max(1, round(v or free)), 0) for r, v in zip(m, h)])
def databar(sym, kind, free):
    def draw(rng):
        g14 = g.gtin14(rng); date = f"{rng.integers(26, 40):02d}{rng.integers(1, 13):02d}{rng.integers(1, 29):02d}"
        if kind != "exp":
            t = (str(rng.integers(0, 2)) if kind == "ltd" else g14[0]) + g14[1:13]; m, h = z.encode(sym, t)
            t += str(-sum(int(c) * (3 if i % 2 == 0 else 1) for i, c in enumerate(t)) % 10); want = "01" + t
        else:
            lot = g.rtext(rng, int(rng.integers(2, 8)), AN); s = [("01", g14), ("17", date), ("10", lot)][:int(rng.integers(1, 4))] if rng.integers(3) else [("01", "9" + g14[1:13]), ("3103", f"{rng.integers(1000, 30000):06d}")]
            if s[0][1][0] == "9" and len(s[0][1]) == 13: t = s[0][1]; s[0] = ("01", t + str(-sum(int(c) * (3 if i % 2 == 0 else 1) for i, c in enumerate(t)) % 10))
            m, h = z.encode(sym, "".join(f"[{a}]{v}" for a, v in s), mode=2, o2=int(rng.integers(1, 4)) if sym == 81 else 0); want = "".join(a + v for a, v in s)
        return rows(m, h, free), want.encode(), True
    return draw
def dmre(rng):
    """Rectangular extension of DataMatrix, versions 31 to 48."""
    import zxingcpp
    for _ in range(200):
        v = int(rng.integers(31, 49)); t = g.rtext(rng, int(rng.integers(6, 60)), AN)
        try: b = zxingcpp.create_barcode(t, zxingcpp.BarcodeFormat.DataMatrix, version=v)
        except Exception: continue
        m = (np.array(b.to_image(scale=1, add_quiet_zones=False)) == 0).astype(np.uint8)
        if m.shape[0] != m.shape[1] and m.shape in DMRE: return m, t.encode(), False
    raise ValueError("no DMRE symbol")
DMRE = {(8, 48), (8, 64), (8, 80), (8, 96), (8, 120), (8, 144), (12, 64), (12, 88), (16, 64), (20, 36), (20, 44), (20, 64), (22, 48), (24, 48), (24, 64), (26, 40), (26, 48), (26, 64)}
def stacked(sym, rowh, lo, hi):
    """Rows of rowh modules, the usual proportion (and the least the standard allows)."""
    def draw(rng):
        for _ in range(100):
            t = g.rtext(rng, int(rng.integers(lo, hi)), [DIG, AN, AN + AN.lower() + ".,:-/"][rng.integers(3)])
            try: m, _ = z.encode(sym, t, o1=-1 if sym == 84 else int(rng.integers(1, 5)), o2=int(rng.integers(1, 5)))
            except ValueError: continue
            if m.shape[0] * rowh > 130: continue
            return np.repeat(m, rowh, 0), t.encode(), False
        raise ValueError("does not fit")
    return draw
def postal(sym, data, want=None):
    """Bars one module wide and one apart, with the heights of the writer times 1.3 to stay close to the real proportions."""
    def draw(rng):
        t, w = data(rng); m, h = z.encode(sym, t)
        return rows(m, [v * 1.3 for v in h], 3), w.encode(), False
    return draw
def imb(rng):
    a = g.rtext(rng, 1, DIG) + str(rng.integers(0, 5)) + g.rtext(rng, 18, DIG); b = g.rtext(rng, int(rng.choice([0, 5, 9, 11])), DIG)
    return a + ("-" + b if b else ""), a + b
def same(cs, *n): return lambda rng: (lambda t: (t, t))(g.rtext(rng, int(rng.choice(n)), cs))
def maxicode(rng):
    t = g.rtext(rng, int(rng.integers(5, 70)), [DIG, AN, AN + AN.lower() + ".,:-/"][rng.integers(3)]); mode = int(rng.integers(2, 6))
    p, c, s = g.rtext(rng, 9, DIG) if mode == 2 else g.rtext(rng, 6, AN), g.rtext(rng, 3, DIG), g.rtext(rng, 3, DIG)
    m, _ = z.encode(57, (p + c + s + "\n" if mode < 4 else "") + t, o1=mode)
    return HexSymbol(m), (("\x1d".join((p, c, s, "")) if mode < 4 else "") + t).encode(), False
class HexSymbol:
    """MaxiCode modules; shape is the size of the drawn symbol in hexagon widths."""
    def __init__(self, m): self.m, self.shape = m, (32 * .8660254 + 1.1547, 30.)
def draw_hexagons(m):
    K = 20; big = np.zeros((int(np.ceil(m.shape[0] * K)), 30 * K), np.float32); pt = lambda x, y: (int(round((x * K - .5) * 16)), int(round((y * K - .5) * 16)))
    for r, c in zip(*np.nonzero(m.m)):
        x, y = c + (1. if r & 1 else .5), r * .8660254 + .57735
        cv2.fillPoly(big, [np.int32([pt(x + dx, y + dy) for dx, dy in ((0, -.57735), (.5, -.288675), (.5, .288675), (0, .57735), (-.5, .288675), (-.5, -.288675))])], 1., cv2.LINE_AA, 4)
    for k in range(5, -1, -1): cv2.circle(big, pt(14.5, m.shape[0] / 2), int((.57735 + .78453 * k) * K * 16), float(k % 2), -1, cv2.LINE_AA, 4)
    return big, K, 0
class DotSymbol:
    """DotCode places, drawn as round dots."""
    def __init__(self, m, size): self.m, self.size, self.shape = m, size, m.shape
def dotcode(rng):
    t = g.rtext(rng, int(rng.integers(5, 60)), [DIG, AN, AN + AN.lower() + ".,:-/"][rng.integers(3)]); m, _ = z.encode(115, t)
    return DotSymbol(m, float(rng.uniform(.75, .95))), t.encode(), False
def draw_dots(m):
    K = 20; big = np.zeros((m.shape[0] * K, m.shape[1] * K), np.float32)
    for r, c in zip(*np.nonzero(m.m)): cv2.circle(big, (int((c * K + K / 2 - .5) * 16), int((r * K + K / 2 - .5) * 16)), int(K / 2 * m.size * 16), 1., -1, cv2.LINE_AA, 4)
    return big, K, 0
def sized(sym, sizes, lo, hi):
    """Matrix type with a random size option; content that does not fit is drawn again."""
    def draw(rng):
        for _ in range(100):
            t = g.rtext(rng, int(rng.integers(lo, hi)), [DIG, AN, AN + AN.lower() + ".,:-/"][rng.integers(3)])
            try: m, _ = z.encode(sym, t, o2=int(rng.choice(sizes)))
            except ValueError: continue
            return m, t.encode(), False
        raise ValueError("does not fit")
    return draw
T = lambda rng, a, b, cs: g.rtext(rng, int(rng.integers(a, b)), cs)
# name: (draw(rng) -> module matrix, payload bytes, gs1 flag; quiet zone; largest module size)
KINDS = {
    "code93": (bars(25, lambda r: T(r, 4, 16, AN + "-. $/+%")), 10, 4.5),
    "codabar": (bars(18, lambda r: T(r, 1, 2, "ABCD") + T(r, 5, 16, DIG + "-$:/.+") + T(r, 1, 2, "ABCD")), 10, 4.5),
    "addon": (addon, 10, 4.5),
    "msi": (bars(47, lambda r: T(r, 4, 12, DIG), luhn, o2=1), 10, 4.5),
    "code11": (bars(1, lambda r: T(r, 4, 12, DIG + "-"), c11), 10, 4.5),
    "industrial25": (bars(7, lambda r: T(r, 6, 10, DIG)), 10, 4.),
    "iata25": (bars(4, lambda r: T(r, 6, 10, DIG)), 10, 4.),
    "matrix25": (bars(2, lambda r: T(r, 6, 12, DIG)), 10, 4.5),
    "datalogic25": (bars(6, lambda r: T(r, 6, 12, DIG)), 10, 4.5),
    "microqr": (sized(97, [1, 2, 3, 4, 4], 2, 16), 2, 9.),
    "rmqr": (sized(145, range(1, 33), 3, 50), 2, 6.),
    "aztec": (sized(92, range(1, 15), 3, 120), 1, 7.),
    "pdf417": (stacked(55, 3, 3, 200), 2, 5.),
    "pdf417comp": (stacked(56, 3, 3, 200), 2, 5.),
    "micropdf": (stacked(84, 2, 3, 60), 1, 6.),
    "postnet": (postal(40, same(DIG, 5, 9, 11)), 6, 5.),
    "planet": (postal(82, same(DIG, 11, 13)), 6, 5.),
    "imb": (postal(85, imb), 6, 5.),
    "royalmail": (postal(70, same(AN, 7, 8, 9)), 6, 5.),
    "kix": (postal(90, same(AN, 7, 8, 9)), 6, 5.),
    "japanpost": (postal(76, same(DIG + "-", 7, 10, 14)), 6, 5.),
    "auspost": (postal(63, lambda r: (lambda t: (t, "11" + t))(g.rtext(r, 8, DIG))), 6, 5.),
    "dotcode": (dotcode, 3, 9.),
    "hanxin": (sized(116, (0,), 5, 120), 2, 9.),
    "maxicode": (maxicode, 1, 9.),
    "dmre": (dmre, 1, 9.),
    "databar": (databar(29, "omni", 33), 4, 6.),
    "databar_stk": (databar(79, "omni", 33), 4, 6.),
    "databar_stkomni": (databar(80, "omni", 33), 4, 6.),
    "databar_ltd": (databar(30, "ltd", 14), 5, 6.),
    "databar_exp": (databar(31, "exp", 34), 4, 5.),
    "databar_expstk": (databar(81, "exp", 34), 4, 5.),
    "pharmacode": (bars(51, lambda r: str(r.integers(64, 131071))), 10, 6.),
}
base_symbol, base_render = g.make_symbol, g.render_symbol
def render_symbol(rng, m, s): return draw_hexagons(m) if isinstance(m, HexSymbol) else draw_dots(m) if isinstance(m, DotSymbol) else base_render(rng, m, s)
def make_symbol(rng, size):
    if not isinstance(size, str): return base_symbol(rng, size)
    for _ in range(50):
        try: return KINDS[size][0](rng)
        except ValueError as e: last = e
    raise last

def job(a):
    g.make_symbol, g.render_symbol = make_symbol, render_symbol
    while True:
        try: return g.build_frame(a)
        except RuntimeError as e:
            if "does not fit" not in str(e): raise
            for c in a[5]["codes"]: c["px"] *= .85

def plan(rng, kinds):
    J = []; U = rng.uniform
    for k in kinds:
        q, top = KINDS[k][1:]; s = lambda px, **kw: dict(size=k, px=min(px, top), quiet=float(q), **({"rot": float(U(-70, 70))} if k in ("pharmacode", "kix") else {}), **kw)  # these have no direction of their own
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
            for c in r["codes"]: fo.write("\t".join(["C", c["hex"], str(int(c["gs1"])), str(round(c["rows"])), str(round(c["cols"])), f"{c['px']:.3f}"] + [f"{v:.2f}" for p in c["quad"] for v in p]) + "\n")
    print(f"{len(res)} frames, {sum(len(r['codes']) for r in res)} codes, {time.time() - t0:.1f}s")
