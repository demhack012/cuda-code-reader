"""Renders the dumps of `diagnose <corpus> "" <dir>`: one crop per missed code.
red = true outline of the missed code, cyan = grown edges, yellow = L corners (p0 and both arms),
green = fitted grids handed to the CPU with their module centres.   usage: overlay.py <dir>"""
import glob, sys
import cv2, numpy as np
for f in sorted(glob.glob(sys.argv[1] + "/*.tsv")):
    rows = [l.rstrip("\n").split("\t") for l in open(f)]
    _, path, w, h = rows[0]; img = np.fromfile(path, np.uint8).reshape(int(h), int(w))
    get = lambda k: [np.array(r[1:], float) for r in rows if r[0] == k]
    for n, m in enumerate(get("M")):
        q = m[:8].reshape(4, 2); c = q.mean(0); R = np.abs(q - c).max() * 1.35; s = 900 / (2 * R); o = c - R
        T = np.array([[s, 0, -o[0] * s], [0, s, -o[1] * s]])
        v = cv2.cvtColor(cv2.warpAffine(img, T, (900, 900), flags=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        P = lambda p: tuple(int(x) for x in (np.asarray(p) - o) * s)
        near = lambda p: np.all(np.abs(np.asarray(p).reshape(-1, 2) - c) < R * 1.05)
        for g in get("S"):
            if near(g): cv2.line(v, P(g[:2]), P(g[2:]), (255, 255, 0), 1, cv2.LINE_AA)
        for g in get("L"):
            if near(g[:8]): cv2.polylines(v, [np.array([P(g[2:4]), P(g[:2]), P(g[6:8])])], False, (0, 255, 255), 2, cv2.LINE_AA)
        for g in get("G"):
            if not near(g[:8]): continue
            r, k = int(g[8]), int(g[9]); a = g[:8].reshape(4, 2).astype(np.float32)
            H = cv2.getPerspectiveTransform(np.float32([[0, r], [k, r], [k, 0], [0, 0]]), a)
            pts = cv2.perspectiveTransform(np.float32([[[x + .5, y + .5] for x in range(k) for y in range(r)]]), H)[0]
            for p in pts: cv2.circle(v, P(p), 2, (0, 220, 0), -1, cv2.LINE_AA)
        cv2.polylines(v, [np.array([P(p) for p in q])], True, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(v, f"{int(m[8])}x{int(m[9])}", (10, 30), 0, .9, (0, 0, 255), 2)
        cv2.imwrite(f"{f[:-4]}_miss{n}.png", v)
