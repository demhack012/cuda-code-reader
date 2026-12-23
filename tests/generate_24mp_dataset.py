"""Synthesises the 2.4 MP corpus. Symbols come from zxing-cpp's zint writer, never from this project.

Output: <out>/frames/*.gray (raw uint8, no header), manifest.tsv (for the C++ runner), truth.json.
Same seed -> same corpus. Use one seed for tuning and another for the reported numbers.
"""
import argparse, json, math, os, time
from multiprocessing import Pool
import cv2
import numpy as np
import zxingcpp
from PIL import Image, ImageDraw, ImageFont

DM = zxingcpp.BarcodeFormat.DataMatrix
SIZES = [(n, n) for n in (10, 12, 14, 16, 18, 20, 22, 24, 26, 32, 36, 40, 44, 48, 52, 64, 72, 80, 88, 96, 104, 120, 132, 144)] + \
        [(8, 18), (8, 32), (12, 26), (12, 36), (16, 36), (16, 48)]
SMALL = [3, 4, 5, 6, 7, 8, 9, 10, 11]           # 16x16 .. 36x36: typical GS1 label sizes
FRAMES = [(2048, 1200), (1936, 1216)]
FONTS = [f for f in ("arial.ttf", "times.ttf", "consola.ttf", "verdana.ttf", "calibri.ttf") if os.path.exists("C:/Windows/Fonts/" + f)]
CS = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"


def gtin14(rng):
    d = [0] + [int(x) for x in rng.integers(0, 10, 12)]
    return "".join(map(str, d)) + str((10 - sum(v * (3 if i % 2 == 0 else 1) for i, v in enumerate(d)) % 10) % 10)


def rtext(rng, n, cs=CS):
    return "".join(cs[i] for i in rng.integers(0, len(cs), n))


def make_symbol(rng, size_idx):
    """Module matrix (1=dark), expected bytes, gs1 flag. GS1 content wherever it fits."""
    cap = {0: 6, 1: 10, 2: 16, 24: 10}.get(size_idx)
    for attempt in range(60):
        if cap:  # too small for (01): short GS1 element strings
            n = max(1, cap - attempt // 6)
            txt, gs1 = "[10]" + rtext(rng, max(1, n - 4), "0123456789"), True
            if attempt > 40: txt, gs1 = rtext(rng, 3, "0123456789"), False
        else:
            txt = "[01]" + gtin14(rng)
            if attempt < 40: txt += "[17]" + f"{rng.integers(26, 40):02d}{rng.integers(1, 13):02d}{rng.integers(1, 29):02d}"
            if attempt < 30: txt += "[10]" + rtext(rng, rng.integers(1, 9))
            if attempt < 20: txt += "[21]" + rtext(rng, rng.integers(1, 13))
            if attempt < 12 and size_idx in range(9, 24): txt += "[240]" + rtext(rng, rng.integers(5, 31))
            if attempt < 8 and size_idx in range(14, 24):
                txt += "".join(f"[{ai}]" + rtext(rng, rng.integers(20, 90)) for ai in range(91, 93 + (size_idx - 14) // 2))
            gs1 = True
        try:
            b = zxingcpp.create_barcode(txt, DM, version=size_idx + 1, **({"gs1": True} if gs1 else {}))
        except Exception:
            continue
        m = (np.array(b.to_image(scale=1, add_quiet_zones=False)) == 0).astype(np.uint8)
        if m.shape == SIZES[size_idx]:
            return m, bytes(b.bytes), gs1
    raise RuntimeError(f"no symbol for size {size_idx}")


def pure_decodes(m, want):
    im = np.pad(255 * (1 - m), 3, constant_values=255).astype(np.uint8)
    im = cv2.resize(im, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    r = zxingcpp.read_barcodes(im, formats=DM)
    return bool(r) and bytes(r[0].bytes) == want


def occlude(rng, m, want):
    """Contiguous damage over 10-25% of the data area (shrunk until RS can still repair it, judged by
    zxing on the pure module grid), then chips in the L and clock borders."""
    R, C = m.shape
    frac = rng.uniform(0.10, 0.25)
    for _ in range(60):
        d = m.copy()
        if rng.random() < 0.5:  # blob
            w = max(1, int(round(math.sqrt(frac * (R - 2) * (C - 2)) * rng.uniform(0.7, 1.4))))
            h = max(1, int(round(frac * (R - 2) * (C - 2) / w)))
            h, w = min(h, R - 2), min(w, C - 2)
            y, x = rng.integers(1, R - h), rng.integers(1, C - w)
            d[y:y + h, x:x + w] = rng.integers(0, 2)
        else:                    # scratch
            t = max(1, int(round(frac * min(R, C) * 0.7)))
            a, b = rng.integers(1, C - 1, 2)
            mask = np.zeros_like(m)
            cv2.line(mask, (int(a), 1), (int(b), R - 2), 1, t)
            mask[0] = mask[-1] = 0; mask[:, 0] = mask[:, -1] = 0
            d[mask > 0] = rng.integers(0, 2)
        if (d != m).any() and pure_decodes(d, want): break
        frac *= 0.88
    else:
        d = m.copy()
    n = max(1, int(R * rng.uniform(0.05, 0.12)))
    y = rng.integers(2, R - n - 1)
    if rng.random() < 0.5: d[y:y + n, 0] = 0
    else: d[R - 1, y if y + n < C else 2:(y if y + n < C else 2) + n] = 0
    x = rng.integers(2, C - 3); d[0, x:x + 2] = rng.integers(0, 2)
    return d


def render_symbol(rng, m, s):
    """High-resolution alpha of 'dark' for one symbol, K px per module."""
    R, C = m.shape
    K = 20 if max(R, C) <= 60 else 12
    if s.get("dpm"):
        big = np.zeros((R * K, C * K), np.float32)
        for y, x in zip(*np.nonzero(m)):
            r = K * 0.5 * s["dpm"] * rng.uniform(0.94, 1.06)
            cv2.circle(big, (int((x + .5 + rng.normal(0, .03)) * K * 16), int((y + .5 + rng.normal(0, .03)) * K * 16)), int(r * 16), 1.0, -1, cv2.LINE_AA, 4)
    else:
        big = np.repeat(np.repeat(m, K, 0), K, 1).astype(np.float32)
        g = s.get("gain", 0)
        if g:
            k = max(1, int(round(abs(g) * K))) + 1
            big = np.pad(big, K)
            big = (cv2.dilate if g > 0 else cv2.erode)(big, np.ones((k, k), np.uint8))
            return big, K, K
    return big, K, 0


def paste(rng, img, m, s, quad):
    """Blends the symbol into img (float32) with 4x supersampling. quad: TL, TR, BR, BL in px."""
    big, K, pad = render_symbol(rng, m, s)
    R, C = m.shape
    if s.get("mirror"): quad = quad[[1, 0, 3, 2]]
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [C, 0], [C, R], [0, R]]), np.float32(quad))
    q = s.get("quiet", 2.0)
    border = np.float32([[[-q, -q]], [[C + q, -q]], [[C + q, R + q]], [[-q, R + q]]])
    qz = cv2.perspectiveTransform(border, H).reshape(-1, 2)
    x0, y0 = np.floor(qz.min(0)).astype(int) - 2
    x1, y1 = np.ceil(qz.max(0)).astype(int) + 2
    S = 4
    T = np.array([[S, 0, S * -x0 + (S - 1) / 2], [0, S, S * -y0 + (S - 1) / 2], [0, 0, 1]], float) @ np.array([[1, 0, -.5], [0, 1, -.5], [0, 0, 1.]])
    A = np.array([[1 / K, 0, (0.5 - pad) / K], [0, 1 / K, (0.5 - pad) / K], [0, 0, 1]])
    alpha = cv2.warpPerspective(big, T @ H @ A, ((x1 - x0) * S, (y1 - y0) * S), flags=cv2.INTER_LINEAR)
    alpha = cv2.resize(alpha, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    zone = np.zeros(alpha.shape, np.float32)
    cv2.fillConvexPoly(zone, np.int32(np.round((qz - [x0, y0]) * 16)), 1.0, cv2.LINE_AA, 4)
    X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x1, img.shape[1]), min(y1, img.shape[0])
    a, z = alpha[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0], zone[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    dst = img[Y0:Y1, X0:X1]
    if s.get("dpm"): bg = dst
    else: bg = dst * (1 - z) + z * s["light"]
    dst[:] = bg * (1 - a) + a * s["dark"]


def make_quad(rng, s, R, C):
    """Corner offsets from the symbol centre after rotation and 3D tilt."""
    p = s["px"]
    pts = np.array([[-C / 2, -R / 2], [C / 2, -R / 2], [C / 2, R / 2], [-C / 2, R / 2]]) * p
    t = math.radians(s.get("tilt", 0))
    X = np.c_[pts, np.zeros(4)]
    if t:
        ax = rng.uniform(0, 2 * math.pi); u = np.array([math.cos(ax), math.sin(ax), 0])
        Kx = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
        X = X @ (np.eye(3) + math.sin(t) * Kx + (1 - math.cos(t)) * Kx @ Kx).T
        dist = max(3.0 * max(R, C) * p, 1200.0)
        X = X[:, :2] * (dist / (dist + X[:, 2:]))
    a = math.radians(s["rot"])
    M = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return X[:, :2] @ M.T


# ---------------- clutter ----------------
def draw_text(rng, W, H, base, ink, n_blocks, box=None):
    im = Image.fromarray(np.uint8(np.clip(base, 0, 255))); d = ImageDraw.Draw(im)
    for _ in range(n_blocks):
        f = ImageFont.truetype("C:/Windows/Fonts/" + FONTS[rng.integers(len(FONTS))], int(rng.integers(12, 40)))
        x, y = (rng.integers(0, W - 100), rng.integers(0, H - 40)) if box is None else box
        for i in range(int(rng.integers(1, 9))):
            words = " ".join(rtext(rng, rng.integers(2, 10), CS + CS.lower() + ".,:;-/()") for _ in range(int(rng.integers(2, 9))))
            d.text((x, y + i * int(f.size * 1.2)), words, fill=int(ink), font=f)
    return np.array(im, np.float32)


def other_code(rng, kind):
    F = zxingcpp.BarcodeFormat
    if kind == "qr": b = zxingcpp.create_barcode(rtext(rng, rng.integers(10, 120)), F.QRCode)
    elif kind == "ean": b = zxingcpp.create_barcode(rtext(rng, 12, "0123456789"), F.EAN13)
    elif kind == "aztec": b = zxingcpp.create_barcode(rtext(rng, rng.integers(10, 60)), F.Aztec)
    elif kind == "pdf": b = zxingcpp.create_barcode(rtext(rng, rng.integers(10, 60)), F.PDF417)
    else: b = zxingcpp.create_barcode(rtext(rng, rng.integers(6, 20)), F.Code128)
    return np.array(b.to_image(scale=1, add_quiet_zones=True))


def add_other(rng, img, kind, n):
    H, W = img.shape
    for _ in range(n):
        c = other_code(rng, kind); k = int(rng.integers(2, 7)) if kind in ("qr", "aztec") else int(rng.integers(2, 4))
        c = cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
        a = rng.choice([0, 90, 180, 270]) if rng.random() < .5 else rng.uniform(0, 360)
        h, w = c.shape; M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1)
        ca, sa = abs(M[0, 0]), abs(M[0, 1]); nw, nh = int(h * sa + w * ca), int(h * ca + w * sa)
        M[0, 2] += nw / 2 - w / 2; M[1, 2] += nh / 2 - h / 2
        if nw >= W or nh >= H: continue
        r = cv2.warpAffine(c, M, (nw, nh), flags=cv2.INTER_AREA, borderValue=225)
        x, y = rng.integers(0, W - nw), rng.integers(0, H - nh)
        img[y:y + nh, x:x + nw] = np.minimum(img[y:y + nh, x:x + nw], 25 + r.astype(np.float32) * (200 / 255))
    return img


def metal(rng, W, H, level):
    n = rng.normal(0, 1, (H, W)).astype(np.float32)
    brushed = cv2.GaussianBlur(n, (0, 0), sigmaX=25, sigmaY=0.7) * 40
    coarse = cv2.resize(rng.normal(0, 1, (12, 20)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) * 8
    return level + brushed + coarse + n * 3


def packaging(rng, W, H):
    img = np.full((H, W), 215, np.float32)
    for _ in range(25):
        x, y, w, h = rng.integers(0, W), rng.integers(0, H), rng.integers(40, 500), rng.integers(20, 300)
        t = rng.random()
        if t < .5: cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), float(rng.integers(30, 230)), -1 if rng.random() < .5 else int(rng.integers(1, 12)))
        elif t < .75: cv2.circle(img, (int(x), int(y)), int(w // 3), float(rng.integers(30, 230)), int(rng.integers(1, 9)))
        else:
            for i in range(0, int(h), 8): cv2.line(img, (int(x), int(y + i)), (int(x + w), int(y + i)), float(rng.integers(40, 120)), 2)
    return img


# ---------------- frames ----------------
def build_frame(job):
    out, idx, seed, suite, cat, f = job
    rng = np.random.default_rng([seed, idx])
    W, H = FRAMES[idx % 2]
    truth = []
    level = f.get("bg", rng.uniform(195, 235))
    if f.get("neg"):
        img = negative(rng, W, H, f["neg"])
    else:
        if f.get("metal"): img = metal(rng, W, H, f["metal"])
        else:
            grain = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.2)
            img = np.full((H, W), level, np.float32) + grain * 3
        if f.get("clutter"):
            img = draw_text(rng, W, H, img, 40, 14); img = add_other(rng, img, "128", 3); img = add_other(rng, img, "qr", 3)
        placed, pending = [], []
        for s in f["codes"]:
            s = dict(s); s.setdefault("rot", float(rng.uniform(0, 360)))
            s.setdefault("light", level); s.setdefault("dark", float(rng.uniform(25, 65)))
            if s.get("contrast"): s["dark"] = s["light"] - s["contrast"]
            if s.get("inverse"): s["light"], s["dark"] = s["dark"], s["light"]
            m, want, gs1 = make_symbol(rng, s["size"])
            if s.get("occl"): m = occlude(rng, m, want)
            R, C = m.shape
            for t in range(400):
                q = make_quad(rng, s, R, C); lo, hi = q.min(0), q.max(0)
                mg = s.get("edge", None)
                if mg is not None:
                    side = rng.integers(4)
                    c = np.array([rng.uniform(-lo[0] + 5, W - hi[0] - 5), rng.uniform(-lo[1] + 5, H - hi[1] - 5)])
                    c = np.where([side == 0, side == 1], -lo + mg, c); c = np.where([side == 2, side == 3], np.array([W, H]) - hi - mg, c)
                else:
                    g = max(12.0, s.get("quiet", 2.0) * s["px"] * 1.5 + 3)
                    if (hi - lo + 2 * g)[0] >= W or (hi - lo + 2 * g)[1] >= H: raise RuntimeError(f"{cat}: symbol does not fit")
                    c = np.array([rng.uniform(g - lo[0], W - g - hi[0]), rng.uniform(g - lo[1], H - g - hi[1])])
                pad = s.get("quiet", 2.0) * s["px"] * 1.5 + 4
                box = np.r_[c + lo - pad, c + hi + pad]
                if all(box[0] > b[2] or box[2] < b[0] or box[1] > b[3] or box[3] < b[1] for b in placed): break
            else:
                continue  # frame is full; the symbol is neither drawn nor counted
            placed.append(box)
            if s.get("neighbour"):  # text / carton edge right at the quiet zone
                x, y = (c + lo).astype(int); qz = int(s.get("quiet", 1) * s["px"]) + 2
                cv2.line(img, (max(int(x) - qz - 3, 0), 0), (max(int(x) - qz - 3, 0), H), 60.0, 3)
                img = draw_text(rng, W, H, img, 40, 1, (int(c[0] + hi[0]) + qz, int(y)))
            pending.append((m, s, q + c))
            truth.append(dict(hex=want.hex(), gs1=gs1, rows=R, cols=C, px=s["px"], quad=(q + c).round(2).tolist()))
        for m, s, q in pending: paste(rng, img, m, s, q)  # after all neighbours, so codes stay intact
        for t in truth:  # degradations positioned relative to each code
            ctr = np.mean(t["quad"], 0); size = np.linalg.norm(np.subtract(t["quad"][0], t["quad"][2]))
            yy, xx = None, None
            if f.get("glare"):
                r = size * rng.uniform(.05, .09); p = ctr + rng.uniform(-.25, .25, 2) * size
                x0, x1, y0, y1 = [int(v) for v in (max(p[0] - 4 * r, 0), min(p[0] + 4 * r, W), max(p[1] - 4 * r, 0), min(p[1] + 4 * r, H))]
                yy, xx = np.mgrid[y0:y1, x0:x1]
                img[y0:y1, x0:x1] += 260 * np.exp(-((xx - p[0]) ** 2 + (yy - p[1]) ** 2) / (2 * r * r))
            if f.get("shadow"):
                a = rng.uniform(0, 2 * math.pi); r = int(size)
                x0, x1, y0, y1 = max(int(ctr[0]) - r, 0), min(int(ctr[0]) + r, W), max(int(ctr[1]) - r, 0), min(int(ctr[1]) + r, H)
                yy, xx = np.mgrid[y0:y1, x0:x1]
                d = (xx - ctr[0]) * math.cos(a) + (yy - ctr[1]) * math.sin(a)
                img[y0:y1, x0:x1] *= 1 - (1 - f["shadow"]) / (1 + np.exp(-d / 3.0))
        if f.get("illum"):
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); a = rng.uniform(0, 2 * math.pi)
            g = ((xx / W - .5) * math.cos(a) + (yy / H - .5) * math.sin(a)) / 1.42 + .5
            if f["illum"] == "radial":
                g = 1 - np.sqrt(((xx - W * rng.uniform(.3, .7)) / W) ** 2 + ((yy - H * rng.uniform(.3, .7)) / H) ** 2) / .9
            img *= np.clip(.3 + .75 * g, .2, 1.1)
        if f.get("lens"):
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); u, v = (xx - W / 2) / (W / 2), (yy - H / 2) / (W / 2); r2 = u * u + v * v
            fwd = lambda k: (xx + (xx - W / 2) * k * r2, yy + (yy - H / 2) * k * r2)
            img = cv2.remap(img.astype(np.float32), *fwd(f["lens"]), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            for t in truth:  # approximate inverse is enough for the truth quads (used for overlays only)
                qd = np.array(t["quad"]); rr = (((qd - [W / 2, H / 2]) / (W / 2)) ** 2).sum(1, keepdims=True)
                t["quad"] = (qd - (qd - [W / 2, H / 2]) * f["lens"] * rr).round(2).tolist()
        if f.get("blur"): img = cv2.GaussianBlur(img, (0, 0), f["blur"])
        if f.get("motion"):
            n = f["motion"]; k = np.zeros((n, n), np.float32); a = rng.uniform(0, math.pi); c = (n - 1) / 2
            for t in np.linspace(-c, c, 8 * n):
                x, y = c + t * math.cos(a), c + t * math.sin(a); xi, yi = int(x), int(y)
                for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
                    if xi + dx < n and yi + dy < n: k[yi + dy, xi + dx] += (1 - abs(x - xi - dx)) * (1 - abs(y - yi - dy))
            img = cv2.filter2D(img, -1, k / k.sum())
    if f.get("poisson"):
        e = f["poisson"]; img = rng.poisson(np.clip(img, 0, 255) * e).astype(np.float32) / e
    sigma = f.get("noise", 0 if f.get("exact") else 1.5)
    if sigma: img = img + rng.normal(0, sigma, img.shape)
    name = f"{idx:04d}_{cat}.gray"
    np.clip(np.round(img), 0, 255).astype(np.uint8).tofile(os.path.join(out, "frames", name))
    return dict(idx=idx, file=name, width=W, height=H, suite=suite, category=cat, codes=truth)


def negative(rng, W, H, kind):
    white = np.full((H, W), 225, np.float32)
    if kind == "blank": return np.full((H, W), rng.uniform(0, 255), np.float32)
    if kind == "noise": return rng.uniform(0, 255, (H, W)).astype(np.float32)
    if kind == "blobnoise":
        n = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), rng.uniform(1.5, 5)); return 128 + 90 * np.sign(n)
    if kind == "1d": return add_other(rng, add_other(rng, white, "128", 14), "ean", 14)
    if kind == "qr": return add_other(rng, white, "qr", 30)
    if kind == "matrix2d": return add_other(rng, add_other(rng, add_other(rng, white, "aztec", 12), "pdf", 8), "qr", 10)
    if kind == "text": return draw_text(rng, W, H, white, 30, 90)
    if kind == "checker":
        k = int(rng.integers(3, 40)); yy, xx = np.mgrid[0:H, 0:W]; a = rng.uniform(0, math.pi) * (rng.random() < .5)
        u, v = xx * math.cos(a) + yy * math.sin(a), -xx * math.sin(a) + yy * math.cos(a)
        return np.where((np.floor(u / k) + np.floor(v / k)) % 2 == 0, 40, 215).astype(np.float32)
    if kind == "packaging": return draw_text(rng, W, H, packaging(rng, W, H), 30, 12)
    img = draw_text(rng, W, H, packaging(rng, W, H), 30, 40)
    img = add_other(rng, add_other(rng, add_other(rng, img, "128", 6), "ean", 4), "qr", 12)
    return img + cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), .8) * 30


def plan(rng):
    """(suite, category, frame spec). geo = gate 1, stress = gate 2, neg = gate 3, extra = reported, not gated."""
    J = []
    def fit_px(i, px, lim=1050): return min(px, lim / math.hypot(*SIZES[i]))
    for i in range(30):                                                   # every size at three scales
        for lo, hi in ((3, 3.5), (4, 6), (7, 10)):
            px = max(3.0, fit_px(i, rng.uniform(lo, hi)))
            J.append(("geo", "all_sizes", dict(codes=[dict(size=i, px=px)])))
    for px in (2.5, 3, 4, 6, 10, 20, 40):
        for k in range(4):
            ids = [i for i in range(30) if math.hypot(*SIZES[i]) * px < 1000 and (i < 9 or i >= 24)]
            n = 8 if px <= 6 else 4 if px <= 10 else 1
            J.append(("extra" if px < 3 else "geo", f"scale_{px}px", dict(codes=[dict(size=int(rng.choice(ids)), px=px) for _ in range(n)])))
    for a in (0, 15, 30, 45, 90, 135, 180, 225, 270, 315):
        J.append(("geo", "rotation", dict(codes=[dict(size=int(rng.choice(SMALL)), px=rng.uniform(3.5, 10), rot=a) for _ in range(6)])))
    for t in (10, 20, 30, 35):
        for k in range(6):
            J.append(("extra" if t > 30 else "geo", f"tilt_{t}deg", dict(codes=[dict(size=int(rng.choice(SMALL + [13, 25, 27, 28])), px=rng.uniform(4.5, 10), tilt=t) for _ in range(4)])))
    for k in range(8): J.append(("geo", "lens", dict(lens=float(rng.choice([-.04, -.02, .02, .04])), codes=[dict(size=int(rng.choice(SMALL + [14, 16])), px=rng.uniform(4, 9), tilt=float(rng.choice([0, 10]))) for _ in range(5)])))
    for k in range(6): J.append(("geo", "border_5px", dict(codes=[dict(size=int(rng.choice(SMALL)), px=rng.uniform(4, 9), rot=float(rng.choice([0, 90, 180, 270, 20, 45])), edge=5) for _ in range(4)])))
    for k in range(6): J.append(("geo", "mirrored", dict(codes=[dict(size=int(rng.choice(SMALL + [13])), px=rng.uniform(4, 9), mirror=True) for _ in range(5)])))
    for n in (1, 2, 5, 10, 20, 50):
        for k in range(4): J.append(("geo" if n <= 20 else "extra", f"multi_{n}", dict(codes=[dict(size=int(rng.choice([4, 5, 6, 7])), px=rng.uniform(3.5, 6 if n < 50 else 4.5)) for _ in range(n)])))
    S = lambda n=6, lo=5, hi=10, **kw: [dict(size=int(rng.choice(SMALL)), px=rng.uniform(lo, hi), **kw) for _ in range(n)]
    st = lambda cat, reps, **f: [J.append(("stress", cat, {k: (v() if callable(v) else v) for k, v in f.items()})) for _ in range(reps)]
    for b in (.6, 1.0, 1.5, 2.0): st(f"blur_{b}", 3, blur=b, codes=S)
    for b in (3, 5, 7): st(f"motion_{b}", 3, motion=b, codes=S)
    for b in (10, 20, 30): st(f"noise_{b}", 3, noise=b, codes=S)
    st("poisson", 3, poisson=lambda: rng.uniform(.1, .4), codes=S)
    for c in (30, 50, 80): st(f"contrast_{c}", 3, codes=lambda: S(contrast=c), noise=3)
    st("illum_linear", 4, illum="linear", codes=S); st("illum_radial", 4, illum="radial", codes=S)
    st("shadow", 4, shadow=lambda: rng.uniform(.35, .6), codes=S); st("glare", 4, glare=True, codes=S)
    st("inverse", 5, bg=lambda: rng.uniform(170, 220), codes=lambda: S(inverse=True))
    st("gain", 5, codes=lambda: S(gain=float(rng.uniform(.15, .25)))); st("loss", 4, codes=lambda: S(gain=-float(rng.uniform(.15, .25))))
    st("dpm_dark", 5, metal=lambda: rng.uniform(150, 190), codes=lambda: S(6, 7, 14, dpm=float(rng.uniform(.65, .8)), dark=float(rng.uniform(30, 70))))
    st("dpm_bright", 5, metal=lambda: rng.uniform(70, 110), codes=lambda: S(6, 7, 14, dpm=float(rng.uniform(.65, .8)), dark=float(rng.uniform(200, 245))))
    st("occlusion", 10, codes=lambda: S(occl=True))
    st("clutter", 6, clutter=True, codes=lambda: S(6, 4, 9)); st("tight_quiet", 6, codes=lambda: S(3, 5, 9, quiet=1.0, neighbour=True))
    st("combined", 6, blur=.8, noise=8, illum="linear", codes=lambda: S(5, 5, 10, tilt=15, gain=.12))
    for kind, n in (("blank", 3), ("noise", 3), ("blobnoise", 5), ("1d", 8), ("qr", 10), ("matrix2d", 8), ("text", 10), ("checker", 10), ("packaging", 8), ("mixed", 12)):
        for _ in range(n): J.append(("neg", "neg_" + kind, dict(neg=kind, exact=kind in ("noise",))))
    return J


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args(); t0 = time.time()
    os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)
    jobs = [(a.out, i, a.seed, *j) for i, j in enumerate(plan(np.random.default_rng(a.seed)))]
    with Pool(a.jobs) as p: res = p.map(build_frame, jobs, chunksize=2)
    json.dump(dict(seed=a.seed, frames=res), open(os.path.join(a.out, "truth.json"), "w"))
    with open(os.path.join(a.out, "manifest.tsv"), "w", newline="\n") as fo:
        for r in res:
            fo.write("\t".join(["F", r["file"], str(r["width"]), str(r["height"]), r["suite"], r["category"], str(len(r["codes"]))]) + "\n")
            for c in r["codes"]:
                fo.write("\t".join(["C", c["hex"], str(int(c["gs1"])), str(c["rows"]), str(c["cols"]), f"{c['px']:.3f}"] + [f"{v:.2f}" for p in c["quad"] for v in p]) + "\n")
    print(f"{len(res)} frames, {sum(len(r['codes']) for r in res)} codes, {time.time() - t0:.1f}s")
