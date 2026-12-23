"""Photos -> raw 8-bit frames for bench_images: native size, and scaled to fit 2048x1200 (either orientation).
usage: prepare_images.py <image folder> <out folder>   (the source folder is only read)"""
import glob, os, sys
import cv2, numpy as np
src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); L = []; n = 0
for f in sorted(glob.glob(src + "/*")):
    g = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_GRAYSCALE)
    if g is None: continue
    h, w = g.shape; s = min(2048 / max(h, w), 1200 / min(h, w))
    for kind, im in [("native", g)] + ([("fit", cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))] if s < 1 else []):
        im.tofile(f"{out}/{n}_{kind}.gray"); L.append(f"{n}_{kind}.gray\t{im.shape[1]}\t{im.shape[0]}\t{n}\t{kind}\t{os.path.basename(f)}")
    n += 1
open(f"{out}/list.tsv", "w", encoding="utf-8").write("\n".join(L) + "\n")
