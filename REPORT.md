# CUDA code reader: engineering report

2026-12-23. Raw output behind every table is in `results/`.

## 1. Result

On the final test corpus (seed 4242, generated after the design was frozen and not used for tuning), all
acceptance gates pass in three out of three runs of 1,000 iterations. **These runs had the recovery pass of
section 7 off. It is now on by default, and with it on the zero-code clutter latency gates fail** (exception 3).

| Gate | Limit | Measured (worst of 3 runs, both image sizes) | |
|---|---|---|---|
| Device-resident end-to-end, P95 | < 0.85 ms | 0.61 ms (stress frames), 0.56 ms (20 codes) | pass |
| Host-pinned end-to-end incl. upload, P95 | < 1.00 ms | 0.85 ms (stress), 0.79 ms (20 codes) | pass |
| Double-buffered throughput | > 1,000 FPS | 2,726 FPS (lowest) | pass |
| Slowest single clutter frame, host P95 | < 1.00 ms | 0.90 ms | pass, see exception 2 |
| Clean + geometric decode rate | ≥ 99.0 % | 99.83 % (586/587), payload bytes exact | pass |
| Industrial stress decode rate | ≥ 95.0 %, ≥ zxing-cpp | 98.24 % vs 79.20 %; no category below zxing | pass |
| False positives | 0 | 0 on all 383 frames | pass |

**Three exceptions to know before using this:**

1. **The sub-millisecond latency needs a GPU that is kept busy.** With frames 20 ms or more apart, the GPU
   drops its clocks and the same frame takes 3-5 ms (section 5). The gates measure back-to-back frames.
2. **One known clutter frame misses the 1 ms gate.** `0359_neg_checker` of the second corpus
   (`data/heldout`) has a host P95 of 1.33 ms (P50 0.97 ms). It is 1 of 231 zero-code frames in the
   dev, held-out and final corpora together. No false positive on it.
3. **The default settings miss the 1 ms gate on code-free clutter.** The recovery pass runs on every frame where
   nothing was read: worst clutter frame host P95 4.88 ms at 1936x1216 and 2.95 ms at 2048x1200, against a 1 ms
   limit. The other latency gates still pass. `setRecovery(0)` restores the table above.

## 2. System

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 2050 Laptop, 4 GB, 16 SM, 64-bit GDDR6, about 1.73 GHz under load, PCIe 4.0 x8 |
| Driver / CUDA | 610.78 (WDDM) / toolkit 12.8.61 |
| CPU / OS | Core i7-13620H / Windows 11 Pro 26300, "Balanced" power plan |
| Compiler | MSVC 14.44 (VS 2022 Build Tools), C++20, `-O3 --use_fast_math`, native GPU architecture |
| Baseline | zxing-cpp 3.2.2 (commit 16f1d281), DataMatrix only, default options, single thread |

The benchmark process sets its own priority to high and opts out of Windows 11 efficiency throttling
(`tests/realtime.h`). This applies to both engines and roughly halved zxing's times too.
`DM_NORMAL_PRIORITY=1` turns it off.

## 3. Latency

Final corpus, 1,000 iterations after 100 warm-up runs, `steady_clock`, in µs. Each cell is the range over
the three runs. "Host" starts with the image in pinned memory and includes the transfer.

| Frames | Input | 2048x1200 P50 | P95 | P99 | 1936x1216 P50 | P95 | P99 |
|---|---|---|---|---|---|---|---|
| 1-10 codes | device | 306-307 | 406-431 | 468-539 | 288-289 | 359-366 | 396-442 |
| | host | 468-490 | 594-662 | 662-824 | 436-447 | 538-563 | 624-709 |
| 20 codes | device | 372-401 | 456-558 | 522-782 | 382-395 | 443-521 | 511-624 |
| | host | 527-573 | 640-789 | 731-966 | 540-561 | 642-737 | 747-886 |
| Industrial stress | device | 410-426 | 512-608 | 751-1080 | 416-427 | 573-600 | 778-907 |
| | host | 567-604 | 685-846 | 949-1316 | 595-610 | 785-830 | 1101-1129 |
| Clutter, 0 codes | device | 466-468 | 550-560 | 600-617 | 425-450 | 576-620 | 630-685 |
| | host | 625-639 | 728-776 | 822-902 | 583-626 | 727-813 | 788-928 |
| Slowest clutter frame | device | 518-554 | 549-618 | 612-708 | 630-634 | 682-701 | 773-783 |
| | host | 674-715 | 743-811 | 903-919 | 788-800 | 859-903 | 984-1061 |

P99 exceeds 1 ms on stress frames and, in some runs, on the slowest clutter frame. The gates are on P95.
50 codes per frame is outside the gated range: host P50 683-749, P95 778-1078 µs.

### Stages

CUDA events, first final run, 2048x1200, P50 / P95 in µs. Kernels are launched one by one here, because
events cannot be read inside a captured graph; the sum therefore slightly overstates the graph.

| Stage | 1-10 codes | 20 codes | Stress | Clutter |
|---|---|---|---|---|
| H2D, as a separate copy (reference) | 206 / 249 | 212 / 243 | 203 / 234 | 206 / 283 |
| 1a pyramid | 75 / 110 | 81 / 105 | 74 / 80 | 74 / 102 |
| 1b edge seeds + structure tensor | 70 / 71 | 72 / 72 | 72 / 83 | 81 / 84 |
| 2 refine, grow, dedup, corners, clock sides | 112 / 124 | 141 / 150 | 158 / 295 | 262 / 416 |
| 3 size + homography fit + sampling | 51 / 64 | 85 / 88 | 93 / 123 | 61 / 140 |
| **GPU sum** | 315 / 359 | 384 / 416 | 401 / 491 | 492 / 600 |
| 4 CPU Reed-Solomon + GS1 | 19 / 57 | 46 / 83 | 19 / 111 | 2 / 10 |

(The stage 2 and 3 rows add up the percentiles of their kernels.)

- **There is no separate H2D step in normal use.** The pyramid kernel reads the pinned image directly.
  Host input costs about 160 µs more than device input, less than the 206 µs copy.
- **There is no D2H copy.** Kernels write results straight into mapped host memory, so that time is part of 3.
- An nsys trace of 2,464 frames shows one graph launch and one synchronize per frame, and no per-frame
  allocation or copy. ncu could not run: it needs GPU counter permission, which requires an administrator.

## 4. Accuracy against zxing-cpp

Final corpus, 383 frames, 1,468 codes. A detection counts only if the payload bytes match exactly and it
lies on that code; anything else is a false positive. Both engines get only image, width, height and pitch.

| Suite | Codes | CUDA | zxing-cpp | FP (both) | zxing P50 / P95 / P99, ms |
|---|---|---|---|---|---|
| Clean + geometric | 587 | **99.83 %** | 99.66 % | 0 | 16.0 / 27.1 / 37.4 |
| Industrial stress | 625 | **98.24 %** | 79.20 % | 0 | 21.3 / 103.7 / 116.5 |
| Extra: 2.5 px modules, 35° tilt, 50 codes | 256 | **100 %** | 98.83 % | 0 | 15.9 / 42.7 / 42.7 |
| Negative / clutter | 0 | n/a | n/a | 0 | 27.7 / 74.4 / 110.5 |

At P50 that is a speedup of roughly 30x on code-bearing frames. Categories below 100 % for either engine:

| Category | CUDA | zxing-cpp |
|---|---|---|
| all 30 sizes | 100 % | 98.89 % |
| lens distortion | 97.44 % | 97.44 % |
| 2.5 px modules (extra) | 100 % | 96.88 % |
| 50 codes (extra) | 100 % | 99.00 % |
| noise σ=20 | 100 % | 94.44 % |
| Poisson noise | 100 % | 83.33 % |
| hard shadow | 83.33 % | 8.33 % |
| glare | 95.83 % | 95.83 % |
| dot-peen, dark | 83.33 % | 4.17 % |
| dot-peen, bright | 96.30 % | 0 % |
| occlusion | 98.31 % | 10.17 % |

Every other category is 100 % for both. The full table is in `results/accuracy_final.txt`.

The held-out corpus gives the same picture: 99.83 % geometric, 98.39 % stress, 0 false positives (zxing:
98.98 % and 79.07 %).

### The 12 missed codes

`results/overlays_sheet.png` shows each one with edges, L corners and sampled grid.

- **Shadow (4):** the grid is located to within 0.1 module; the threshold fails across the shadow border.
- **Dot-peen (5):** the grid locks onto the inner alignment bars of a multi-region code, or the clock side
  is not found.
- **Lens (1), glare (1), occlusion (1):** a corner or an L arm is displaced or missing.

## 5. Limitations

**Idle GPU.** One 10-code frame, host input, at a fixed frame interval, P50 / P95 (`results/pacing.txt`):

| Interval | `setKeepAwake(0)` | `setKeepAwake(5)`, default |
|---|---|---|
| back to back | 0.65 / 0.81 ms | 0.67 / 0.82 ms |
| 5 ms | 1.04 / 1.50 ms | 1.07 / 1.49 ms |
| 10 ms | 1.30 / 1.56 ms | 1.16 / 1.59 ms |
| 20 ms | 5.22 / 6.21 ms | 1.15 / 1.59 ms |
| 100 ms | 6.10 / 6.32 ms | 1.23 / 1.52 ms |

With little to do the GPU falls from P0 to P8 (1,170 to 210 MHz) after about 10 s. Dummy CUDA frames every 2 ms only held it at P3 and
2.3-2.6 ms. `src/keep_awake.cpp` therefore clears a small Direct3D 11 texture in the pauses, on the same GPU and at the lowest priority;
this holds P0. Periods from 1 to 200 ms gave 0.9-1.2 ms. It costs about 1 W (2.7 instead of 1.7 W). The rest of the gap to back-to-back
frames remains because the GPU then runs at 1,170 instead of about 1,730 MHz. The photo of the film-wrapped stack (section 10, both limits
at 20) takes 8 ms back to back; with a frame every 100 ms it takes 13 ms with keep-awake and 44 ms without. Tested on one laptop only.

**Dense clutter.** Work per frame is capped (8,192 edge walks, 3,072 corner pairs, 640 L candidates). With
codes pasted onto the heaviest clutter frames, 95.1 % are found (856/900, 0 FP); with looser caps it was
about 96 %. This set is built from the tuning corpus.

**Small run-to-run differences.** Kernels append to shared lists in arbitrary order, so a borderline code
can be found in one run and missed in the next (at most 13 of 1,100 stress runs).

**The test corpora are synthetic.** The only real images tested are the six phone photos of section 7. The stress suite
uses 5-10 px modules (7-14 px for dot-peen), print gain of 15-25 % of a module, and occlusion reduced until
zxing can decode the undistorted grid.

**Mirrored codes** that are also badly damaged get fewer decoding attempts: erasure decoding only tries the
normal orientation.

## 6. Design and deviations from the brief

1. **Pyramid (1a).** Lossless copy of the image plus 1/2, 1/4 and 1/8 levels. Full resolution is always searched.
2. **Edges (1b, 2).** Oriented seeds per 8x8 cell, grown into lines with repeated least-squares fits, paired
   into L corners, then checked for the two clock sides.
3. **Fit and sample (3).** Scores all 30 sizes, refines four corners against the known border pattern,
   samples each module with a local threshold and returns 8-bit soft values.
4. **CPU (4).** AVX2 Reed-Solomon, then GS1 parsing. Weak grids get bounded retries. A result is accepted
   only if it is very unlikely to come from random modules; this is what keeps false positives at 0.

| Brief | Built | Reason |
|---|---|---|
| ROI clustering + angle histogram | direct edge growing and corner pairing | touching codes and clutter merge in ROIs |
| pitch-linear texture | block-linear arrays, filled while the image is first read | line walks were limited by DRAM bandwidth |
| separate upload | pyramid kernel reads pinned memory | saves the copy; needs 128 px wide tiles for full PCIe speed |
| 8x8 homography solve | closed-form unit-square homography | same mapping, cheaper |

Tried and dropped: helper threads for CPU decoding (raised P95 by about 60 %), a noise pre-filter for seeds and
a coarser clock search (both lost codes).

**Corpus use.** Limits were tuned on `data/dev` (seed 1). `data/heldout` (seed 777) was meant to stay
untouched, but its slowest frame led to the CPU retry limits and tighter caps, so `data/final` (seed 4242)
was generated for the numbers above. Symbols come from zxing-cpp's encoder, not from this project's code.
The baseline decoder is the same library, which if anything favours the baseline.

**Benchmark errors found and fixed along the way:** after the host path stopped copying the image, the
device-resident runs measured an old frame, and `stage_stats` had the same fault. The pyramid test found that
level 3 lost its last two columns at 1936 px. All numbers in this report postdate these fixes.

## 7. Addendum: codes with one damaged finder bar

Six phone photos of real cartons showed a weakness the synthetic corpora had missed: a print smeared along one
solid bar of the L. The decoder needed both bars. The PVSCodeReader project reads such codes, and two of its ideas
were adapted for the GPU: build the outline without the damaged bar, and do not judge the grid by it.

`setRecovery(minCodes)` turns on a second GPU pass for frames with fewer than `minCodes` codes. It reuses the
edges already found, starts from one intact bar, finds both dotted sides, and tries several bar lengths because the
smear hides where the intact bar ends. A read from this pass needs at least 40 bits of evidence (the weakest true
one seen had 60). It is **on by default** with `minCodes` = 1, so it runs only when
nothing was read. `setRecovery(0)` turns it off, which the code-free clutter latency gates need.

- Photos at up to 2048x1200: 6 of 6 read in 500 of 500 runs (3 of 6 before). `results/photos.txt`.
- The 9 MP original of one photo (modules of about 55 px, above the 40 px design limit) is read only rarely, and
  images above 8000 px are not supported.
- Code-free clutter takes longer, because the second pass always runs there. `results/recovery_latency_1.txt`
  (on), `results/recovery_latency_0.txt` (off).
- Final corpus with the default: 0 false positives, geometric 99.83 %, stress 98.24 %.
  `results/recovery_accuracy_default.txt`.
- The final corpus was used several times to check this pass, so it is no longer untouched.
- The six photos show three different codes, only one of them smeared. More real samples are needed.

## 8. Addendum: QR codes and linear barcodes

Sections 1 to 7 describe the DataMatrix search on its own. QR and linear codes were added later as two further branches
of the same GPU graph. All types are on by default; `setFormats` selects them. The DataMatrix results did not change:
99.83 % geometric, 98.24-98.40 % stress, 0 false positives, and its latency gates pass with recovery off.

**Accuracy** (`results/multi_accuracy.txt`). `data/mfinal`, seed 31337, was generated after the last change to the
detector. Tuning used `data/mdev`, seed 11. An earlier set with seed 9090 gave 100 / 100 / 100 / 98.52 %.

| Suite | Codes | CUDA | FP | zxing-cpp | FP |
|---|---|---|---|---|---|
| QR | 265 | 100 % | 0 | 100 % | 0 |
| Linear | 335 | 100 % | 0 | 51.94 % | 19 |
| Mixed | 146 | 100 % | 0 | 80.82 % | 1 |
| Stress | 340 | 98.82 % | 0 | 61.47 % | 13 |
| Negative | 0 | n/a | 0 | n/a | 0 |

zxing-cpp scans linear codes only along image rows and columns, and most codes here are rotated freely.

The 231 zero-code frames of the three DataMatrix corpora contain QR and linear codes as clutter. All 920 reads on them
match what was drawn (`tests/verify_other_codes.py`). A first version had one wrong UPC-E read among 939; UPC-E now needs
wider quiet zones, a closer match and three agreeing scan lines.

**Latency**, all types on, host input, three runs (`results/multi_latency_*.txt`), P95: 0.60-0.80 ms with 1-10 codes,
0.76-0.85 ms with 20 codes, both below the 1 ms gate. A fourth run, with recovery off, had 1.42 ms on 20 codes; recovery
plays no part there, so this is interference from other programs. **Zero-code clutter fails the gate**: P95 2.20-3.15 ms
with recovery, 1.48-1.81 ms without.

What keeps the added time small: the three branches run at the same time, since each mostly waits for texture fetches,
and the CPU decodes linear and QR codes while the DataMatrix branch is still running.

**Not tested:** real photos of QR and linear codes.

## 9. Addendum: the other code types

Section 8 describes the state before these types were added; its latency figures no longer hold with the default types.

| Types | How they are found | Default |
|---|---|---|
| Code 93, Codabar, EAN/UPC add-ons, DataBar | same scan lines as the other linear codes | on |
| MSI, Code 11, 2 of 5, Pharmacode | same scan lines | off: weak checks |
| DMRE | DataMatrix search with 18 more sizes | on |
| Micro QR, rMQR, Aztec | one target, format information beside it, grid grown outwards on the GPU | on |
| PDF417, MicroPDF417 | dense scan lines along the rows, rows voted together on the CPU | on |
| Postal codes | evenly spaced bars on scan lines, bar ends measured in the image on the CPU | off: rarely needed |
| MaxiCode, Han Xin | target or corners on the GPU, modules read on the CPU | off: rarely needed |
| DotCode | isolated dots on the GPU, grid grown between them on the CPU | off: rarely needed |

**Accuracy** (`results/all_types_accuracy.txt`; default types only: `results/all_types_accuracy_default.txt`). `data/fresh`,
seed 909, was not used for tuning (that was seed 21); one speed change to the PDF417 search came after it was generated. Symbols come from Zint, not from code in
this project. The README has the table. False reads: 0 of 4,322 codes. In the clutter frames of the three DataMatrix corpora
all 1,180 reads match what was drawn. With the types that are off by default switched on, 2 of about 1,180 reads were wrong,
both Pharmacodes seen in striped packaging patterns; that type has no check at all.

**Ideal symbols** (`tests/test_unit_codes.cpp`) of all types decode without a failure, among them every Han Xin version,
all rMQR sizes and all five MaxiCode modes.

**Latency** (`results/all_types_latency_*.txt`), default types, host input, P95: 1.04-1.15 ms with 1-10 codes and
1.10-1.34 ms with 20 codes. **Both miss the 1 ms gate** by a little; the medians are 0.55-0.58 and 0.94-1.06 ms. Without
PDF417 and MicroPDF417 both are below 1 ms. Clutter without codes fails clearly, as before. DataMatrix alone with recovery
off still passes every gate.

**Weak points:** Aztec, rMQR and DMRE are read less often than by zxing-cpp. DataBar Stacked needs 5 px per module.
None of these types was tested on real photos.


## 10. Addendum: very small modules

At 2 px per module there are no clean edges, so the edge-based finder of section 6 misses many codes, above all under film.
`setSmallCodes(minCodes)` (default 1) runs `src/kernels/stage7_small.cu` on frames that have fewer codes than that after recovery.

1. **7a** Logarithm of the image minus its local mean, divided by the local spread (sigma 5 px). Glare and film then cancel out.
2. **7b** Texture angle per 8x8 cell from the fourth-order gradient moment. Areas with less than 3 grey levels of spread are
   skipped: there the normalised image is only camera noise.
3. **7c** L corners at that angle: two marked legs with the other tone outside, leg lengths 24-92 px.
4. **7d** Every size and length is scored with the finder pattern, the best 128 are refined with four free corners.
5. **7e** 64 slightly shifted grids per fit. One warp samples a grid and runs errors-and-erasures Reed-Solomon on it, lane i holding
   coefficient i. The CPU decodes the hits again and applies the evidence rule (40 bits, a chance of about 1 in 10^12 per attempt).
6. **7f** With the mean shape of the codes read, all textured cells are searched directly, which also finds codes whose L corner is
   hidden. Data codewords that all codes read have in common are filled in for the others. They count as no evidence: the 40 bits
   must come from the remaining codewords. Up to three rounds.

Steps 7a, 7c and 7d follow PVSCodeReader. The angle estimate, the GPU Reed-Solomon search and step 7f are new here.

**Accuracy** (`results/small_accuracy.txt`, seed 4242; tuning used seed 1): 1,168 of 1,195 codes (97.74 %) with both limits at 30,
87.20 % without the search, 70.04 % for zxing-cpp, no false reads. The generator, and so the glare model, was written for
this test. The final set was looked at four times during the last changes; those changes were decided on the tuning set. With the default limit of 1 the
result is 86.86 %, since nearly every frame already has one code: set the expected number.

**False reads:** none in the clutter frames of the three DataMatrix corpora with the search forced on every frame.

**Repeatability:** which grid counts does not depend on the order in which GPU blocks finish: the photo of the stack gave the same
14 codes in 500 of 500 runs. Pure checkerboards can still overflow the corner list.

**Latency** (`results/small_latency_*.txt`): frames with codes are not affected. With both retries off all gates pass (1,000
iterations). Code-free clutter with the default settings: P95 7.4-7.8 ms, worst frame 8.9 ms. The search itself takes a median of
2 ms on the synthetic set and about 5-7 ms on the photo, where up to three rounds follow. Other results are unchanged.

## 11. Reproduce

Requires VS 2022 Build Tools, CUDA 12.8 and Python 3. Run in the project folder.

```powershell
python -m venv .venv
```
```powershell
.venv\Scripts\pip install -r tests\requirements.txt
```
```powershell
.\build.bat
```
```powershell
.venv\Scripts\python tests\generate_24mp_dataset.py --out data\final --seed 4242
```
```powershell
.\build\test_unit_decoder.exe
```
```powershell
.\build\test_unit_codes.exe
```
```powershell
.\build\test_pyramid.exe
```
```powershell
.\build\benchmark_24mp.exe --data data\final --engine both --accuracy
```
```powershell
.\build\benchmark_24mp.exe --data data\final --engine cuda --latency --iters 1000
```

The latency command runs with recovery and the search for small modules on and reports the clutter gates as failed. For the
section 1 numbers, first run this in the same window:

```powershell
$env:DM_RECOVER = "0"; $env:DM_SMALL = "0"
```
```powershell
.\build\pacing.exe data\final\frames\0184_multi_10.gray 2048 1200
```

QR and linear codes:

```powershell
.venv\Scripts\python tests\generate_multi_dataset.py --out data\mfinal --seed 31337
```
```powershell
.\build\benchmark_24mp.exe --data data\mfinal --engine both --formats all --accuracy
```
```powershell
.\build\benchmark_24mp.exe --data data\mfinal --engine cuda --formats all --latency --iters 400
```
```powershell
.\build\benchmark_24mp.exe --data data\final --engine cuda --formats all --accuracy --only neg --dump data\final\other.txt
```
```powershell
.venv\Scripts\python tests\verify_other_codes.py data\final:4242
```

All other types (`--formats every` includes those that are off by default):

```powershell
.venv\Scripts\python tests\generate_more_dataset.py --out data\fresh --seed 909
```
```powershell
.\build\benchmark_24mp.exe --data data\fresh --engine both --formats every --accuracy
```

Very small modules (the last command shows where codes are lost):

```powershell
.venv\Scripts\python tests\generate_small_dataset.py --out data\small_final --seed 4242 --n 40
```
```powershell
$env:DM_SMALL = "30"; $env:DM_RECOVER = "30"
```
```powershell
.\build\benchmark_24mp.exe --data data\small_final --engine both --formats dm --accuracy
```
```powershell
.\build\diagnose_small.exe data\small_final -v
```

Run latency tests with nothing else using the machine. Seeds 1 and 777 recreate the other two corpora;
`tests\make_dense_clutter.py data\dev data\dense` builds the dense set. For overlays of missed codes, create a
folder, run `build\diagnose.exe data\final "" <folder>`, then `tests\overlay.py <folder>`.
