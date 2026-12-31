"""DataMatrix codes with very small modules (1.6 - 4 px), some under glare and film. Symbols come from zxing-cpp's writer.

usage: generate_small_dataset.py --out data/small_dev --seed 1 [--n 24]     frames per category; same format as generate_24mp_dataset.py
  clean   single codes at any angle, both polarities, slight blur
  film    the same under glare streaks, reflections and folds
  stack   15 - 24 film-wrapped boxes: same product, date and lot, only the serial number differs; text next to each code
Tune with one seed, report numbers from another.
"""
import argparse, math, os
from multiprocessing import Pool
import cv2
import numpy as np
from generate_24mp_dataset import make_symbol, gtin14, rtext, DM
import zxingcpp

FR = [(1224, 1024), (2048, 1200), (1936, 1216)]


def symbol(txt, size_idx):
    b = zxingcpp.create_barcode(txt, DM, gs1=True, version=size_idx + 1)
    return (np.array(b.to_image(scale=1, add_quiet_zones=False)) == 0).astype(np.uint8), bytes(b.bytes)


def smooth(rng, h, w, s, aniso=1., ang=0.):
    """Smooth random field in 0..1, stretched along ang."""
    n = 6; g = rng.random((max(4, int(h / s) + n), max(4, int(w / (s * aniso)) + n))).astype(np.float32)
    S = 1.5 * max(h, w); g = cv2.resize(g[: max(4, int(S / s)), : max(4, int(S / (s * aniso)))], (int(S), int(S)), interpolation=cv2.INTER_CUBIC)
    M = cv2.getRotationMatrix2D((S / 2, S / 2), ang, 1); M[:, 2] += (w / 2 - S / 2, h / 2 - S / 2)
    return np.clip(cv2.warpAffine(g, M, (w, h), borderMode=cv2.BORDER_REFLECT), 0, 1)


def film(rng, img, k):
    """Wrinkled film: multiplies by 1 - dim and adds reflections, both mostly smooth over a code; a few sharp folds."""
    h, w = img.shape
    a = rng.uniform(0, 180); gl = smooth(rng, h, w, rng.uniform(14, 40), rng.uniform(2, 6), a) ** rng.uniform(3, 6)
    gl = gl * smooth(rng, h, w, 160) * 2 * k
    img = img * (1 - .35 * k * smooth(rng, h, w, 60)) + 150 * gl
    for _ in range(rng.integers(0, int(8 * k) + 2)):          # folds: thin bright or dark lines
        p = rng.uniform(0, 1, (2, 2)) * (w, h); o = np.zeros((h, w), np.float32)
        cv2.line(o, tuple(int(v) for v in p[0]), tuple(int(v) for v in p[1]), 1., int(rng.integers(1, 4)), cv2.LINE_AA); img = img + o * rng.uniform(-30, 60)
    return img


def draw(img, m, q, light, dark, inv):
    """Pastes symbol m (1 = marked) with corners q (TL TR BR BL, continuous px); area sampling through 5x supersampling."""
    n = m.shape[0]; k = 5; t = np.pad(m, 2).astype(np.float32); t = cv2.resize(t, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    x0, y0 = np.floor(q.min(0) - 8).astype(int); x1, y1 = np.ceil(q.max(0) + 8).astype(int); x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, img.shape[1]), min(y1, img.shape[0])
    H = cv2.getPerspectiveTransform(np.float32([[16, 16], [16 + 8 * n, 16], [16 + 8 * n, 16 + 8 * n], [16, 16 + 8 * n]]) - .5, np.float32((q - (x0, y0)) * k - .5))
    size = ((x1 - x0) * k, (y1 - y0) * k)
    a = cv2.warpPerspective(t, H, size, flags=cv2.INTER_LINEAR); c = cv2.warpPerspective(np.ones_like(t), H, size, flags=cv2.INTER_LINEAR)
    a, c = (cv2.resize(v, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA) for v in (a, c))
    mark, back = (light, dark) if inv else (dark, light)
    r = img[y0:y1, x0:x1]; r[:] = r * (1 - c) + c * back + a * (mark - back)


def quad(rng, x, y, s, ang, skew):
    q = np.float32([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]]) * s
    q[:, 0] += q[:, 1] * rng.uniform(-skew, skew); q *= rng.uniform(1 - skew / 3, 1 + skew / 3, 2); q += rng.normal(0, .004 * s, (4, 2))
    c, sn = math.cos(ang), math.sin(ang); return (q @ np.array([[c, sn], [-sn, c]]) + (x, y)).astype(np.float32)


def text(rng, img, x, y, lines, h, v):
    m = np.zeros(img.shape, np.uint8)
    for i, l in enumerate(lines): cv2.putText(m, l, (int(x), int(y + i * h * 1.35)), cv2.FONT_HERSHEY_SIMPLEX, h / 22, 255, 1, cv2.LINE_AA)
    img += (v - img) * (m / np.float32(255))


def frame(job):
    out, seed, i, cat = job; rng = np.random.default_rng([seed, i, len(cat)]); w, h = FR[rng.integers(0, 3)]; codes = []; cv2.setNumThreads(1)
    img = np.full((h, w), rng.uniform(15, 60) if cat == "stack" else rng.uniform(40, 200), np.float32) + 25 * smooth(rng, h, w, 200)
    if cat == "stack":
        cols = int(rng.integers(3, 5)); rows = int(rng.integers(5, 7)); si = int(rng.choice([6, 7, 7, 8])); n = 10 + 2 * si; px = rng.uniform(1.75, 2.8); s = px * n
        bw, bh = s * rng.uniform(4.2, 4.8), s * rng.uniform(2.6, 3.0); f = min(1, (w - 40) / (cols * bw), (h - 40) / (rows * bh)); bw *= f; bh *= f; s = min(s, bh * .6); px = s / n
        X, Y = rng.uniform(15, w - cols * bw - 15), rng.uniform(15, h - rows * bh - 15); inv = rng.random() < .75
        g, lot, date = gtin14(rng), rtext(rng, 5), f"{rng.integers(26, 34)}{rng.integers(1, 13):02d}{rng.integers(1, 29):02d}"; sn = int(rng.integers(10 ** 12, 9 * 10 ** 12)); tilt = rng.normal(0, .03)
        for r in range(rows):
            for c in range(cols):
                x, y = X + c * bw, Y + r * bh; panel = rng.uniform(28, 50) if inv else rng.uniform(140, 200); mark = panel + rng.uniform(45, 110) * (1 if inv else -1)
                cv2.rectangle(img, (int(x + 2), int(y + 2)), (int(x + bw - 3), int(y + bh - 3)), float(rng.uniform(170, 235)), -1)
                cv2.rectangle(img, (int(x + 4), int(y + 4)), (int(x + bw - 8), int(y + bh * .74)), float(panel), -1)
                ser = str(sn + int(rng.integers(1, 10 ** 11))).zfill(14); 
                m, b = symbol(f"[01]{g}[17]{date}[10]{lot}[21]{ser}", si); q = quad(rng, x + .7 * s, y + .37 * bh + 2, s, tilt + rng.normal(0, .02), .07)
                draw(img, m, q, max(mark, panel), min(mark, panel), inv); codes.append((b, n, px, q)); text(rng, img, x + 1.45 * s, y + .2 * bh, [f"GTIN {g}", date, lot, f"SN {ser}"], .13 * bh, mark)
        img = film(rng, img, rng.uniform(.3, 1.))
    else:
        for _ in range(int(rng.integers(3, 9))):
            si = int(rng.integers(0, 9)); m, b, _ = make_symbol(rng, si); n = 10 + 2 * si; px = rng.uniform(1.6, 4.0); s = px * n; r = .75 * s + 30
            for _ in range(50):
                x, y = rng.uniform(r, w - r), rng.uniform(r, h - r)
                if all(math.hypot(x - c[3][:, 0].mean(), y - c[3][:, 1].mean()) > r + .75 * c[1] * c[2] for c in codes): break
            else: continue
            inv = rng.random() < .5; lo = rng.uniform(20, 90); hi = lo + rng.uniform(60, 140)
            q = quad(rng, x, y, s, rng.uniform(-math.pi, math.pi), .06); c = q.mean(0); cv2.fillConvexPoly(img, np.int32(c + (q - c) * 1.25), float(lo if inv else hi)); draw(img, m, q, hi, lo, inv); codes.append((b, n, px, q))
            if rng.random() < .5: text(rng, img, min(x + .8 * s, w - 90), y, [rtext(rng, 12), rtext(rng, 9)], 11, lo if not inv else hi)
        if cat == "film": img = film(rng, img, rng.uniform(.25, .7))
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(.35, .75)); img = img + rng.normal(0, rng.uniform(.8, 3), img.shape)
    name = f"{i:04d}_{cat}.gray"; np.clip(img + .5, 0, 255).astype(np.uint8).tofile(f"{out}/frames/{name}")
    L = [f"F\t{name}\t{w}\t{h}\tsmall\t{cat}\t{len(codes)}"] + ["\t".join(["C", b.hex(), "1", str(n), str(n), f"{px:.2f}"] + [f"{v:.2f}" for v in q.ravel()]) for b, n, px, q in codes]
    return "\n".join(L)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--out", required=True); a.add_argument("--seed", type=int, required=True); a.add_argument("--n", type=int, default=24); a = a.parse_args()
    os.makedirs(a.out + "/frames", exist_ok=True); cats = ["clean", "film", "stack"]
    with Pool(8) as p: L = p.map(frame, [(a.out, a.seed, i, cats[i % 3]) for i in range(3 * a.n)], 1)
    open(a.out + "/manifest.tsv", "w", newline="\n").write("\n".join(L) + "\n"); print(sum(l.count("\n") for l in L), "codes in", len(L), "frames")
