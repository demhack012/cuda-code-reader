"""Pastes the codes of clean multi-code frames (with a 2-module quiet zone) onto the heavy negative
frames of a corpus. Shows what the fixed per-frame work limits cost when clutter saturates them.
usage: make_dense_clutter.py <corpus> <out>"""
import json, os, sys
import cv2, numpy as np
src, out = sys.argv[1:3]
frames = json.load(open(f"{src}/truth.json"))["frames"]
load = lambda f: np.fromfile(f"{src}/frames/{f['file']}", np.uint8).reshape(f["height"], f["width"])
os.makedirs(f"{out}/frames", exist_ok=True)
donors = [f for f in frames if f["category"] == "multi_10"]
lines, n = [], 0
for f in frames:
    if f["category"] not in ("neg_mixed", "neg_text", "neg_checker", "neg_1d", "neg_blobnoise"): continue
    for d in [d for d in donors if d["width"] == f["width"]]:
        bg, fg = load(f), load(d); mask = np.zeros_like(bg)
        for c in d["codes"]:
            q = np.array(c["quad"], np.float32); m = q.mean(0)
            grow = 1 + 4 / min(c["rows"], c["cols"])
            cv2.fillConvexPoly(mask, np.round(m + (q - m) * grow).astype(np.int32), 1)
        name = f"{n:04d}_{f['category'].replace('neg', 'dense')}.gray"; n += 1
        np.where(mask, fg, bg).astype(np.uint8).tofile(f"{out}/frames/{name}")
        lines.append(f"F\t{name}\t{f['width']}\t{f['height']}\tdense\t{name[5:-5]}\t{len(d['codes'])}")
        for c in d["codes"]:
            lines.append("\t".join(["C", c["hex"], str(int(c["gs1"])), str(c["rows"]), str(c["cols"]), f"{c['px']:.3f}"] + [f"{v:.2f}" for p in c["quad"] for v in p]))
open(f"{out}/manifest.tsv", "w").write("\n".join(lines) + "\n")
print(n, "frames")
