# CUDA code reader

Finds and decodes DataMatrix, QR, linear and many other code types in 8-bit gray camera frames on an NVIDIA GPU, all
in one pass.
Written in CUDA and C++20 for 2.4 MP images (2048x1200 and 1936x1216). A frame with 1-10 codes typically takes
about 0.55 ms (median) on a laptop RTX 2050 with the default types on, including the transfer to the GPU.

- **DataMatrix** (all 30 ECC 200 sizes and the 18 rectangles of DMRE) and **QR** (versions 1-40, all correction levels), both with GS1.
- **PDF417** (also compact) and **MicroPDF417**.
- **Micro QR**, **rMQR** (all 32 sizes) and **Aztec** (compact and full).
- **Linear:** Code 128, GS1-128, EAN-13, EAN-8, UPC-A, UPC-E, Code 39, ITF, Code 93 and Codabar. EAN and UPC add-ons
  (2 or 5 digits) are in `message.addOn`.
- **GS1 DataBar:** Omnidirectional, Stacked, Limited, Expanded and Expanded Stacked.
- **Off by default**, because other patterns can pass for them: MSI, Code 11, 2 of 5 (Industrial, IATA, Matrix, Data
  Logic) and Pharmacode. Add `kWeakFormats` to `setFormats` to read them.
- **Off by default**, because few places need them and they cost time: postal codes (POSTNET, PLANET, Intelligent Mail,
  Royal Mail 4-state, KIX, Japan Post, Australia Post), MaxiCode, Han Xin and DotCode. Add `kRareFormats` to read them.
- Any rotation, dark on light or light on dark, mirrored matrix codes, many codes per frame.
- Types you do not need can be switched off to save time.
- Input is only the image, its size and its pitch. No regions, sizes or code counts are needed.
- Reads DataMatrix codes with one damaged finder bar through a second GPU pass (recovery, on by default).
- Reads DataMatrix codes with **very small modules** (about 1.6-4 px), also white on dark, under glare or film, and many per frame.
- Reports the type, the GS1 flag (`]d2`, `]Q3`, `]C1`), corner positions and error-correction statistics.

## Results

Measured on an RTX 2050 Laptop (4 GB) and a Core i7-13620H under Windows 11, against zxing-cpp 3.2.2 (default
options, single thread). A code counts only if its payload matches byte for byte.

**DataMatrix accuracy**, 383 synthetic frames with 1,468 codes. These figures are with recovery off; with the default
settings the three CUDA percentages came out the same.

| Test set | Codes | This project | zxing-cpp | False reads |
|---|---|---|---|---|
| Clean and geometric | 587 | **99.83 %** | 99.66 % | 0 |
| Industrial stress (shadow, glare, dot-peen, noise, damage) | 625 | **98.24 %** | 79.20 % | 0 |
| Extra (2.5 px modules, 35° tilt, 50 codes) | 256 | **100 %** | 98.83 % | 0 |

**QR and linear codes**, 316 synthetic frames with 1,086 codes, default types on:

| Test set | Codes | This project | zxing-cpp | False reads (ours / zxing-cpp) |
|---|---|---|---|---|
| QR: size, scale, rotation, tilt, GS1, mirrored | 265 | **100 %** | 100 % | 0 / 0 |
| Linear, most at random angles | 335 | **100 %** | 51.94 % | 0 / 19 |
| QR, linear and DataMatrix mixed, 1-20 per frame | 146 | **100 %** | 80.82 % | 0 / 1 |
| Stress on QR and linear codes | 340 | **98.53 %** | 61.47 % | 0 / 13 |

zxing-cpp looks for linear codes only along rows and columns of the image, so random angles explain most of its misses.
This is not a comparison for upright codes.

**All other types**, 1,419 synthetic frames with 4,322 codes made with Zint from a new seed. Every set has sizes from 2 or
2.5 px per module up, free rotation, tilt up to 20°, blur, noise, shadow, glare, low contrast and inverse printing. There
was **no false read** in any of them (zxing-cpp: 74, of which 63 are EAN codes whose add-on it does not return by default).

| Type | This project | zxing-cpp | Type | This project | zxing-cpp |
|---|---|---|---|---|---|
| Code 93 | 99.21 % | 34.13 % | Micro QR | 97.76 % | 91.79 % |
| Codabar | 98.40 % | 29.60 % | rMQR | 85.07 % | **94.03 %** |
| EAN/UPC with add-on | 100 % | see above | Aztec | 83.58 % | **95.52 %** |
| MSI | 100 % | - | PDF417 | 96.83 % | 4.76 % |
| Code 11 | 99.24 % | - | Compact PDF417 | 86.15 % | 4.62 % |
| 2 of 5 (four kinds) | 100 % | - | MicroPDF417 | 90.30 % | 40.30 % |
| Pharmacode | 100 % | - | DMRE | 89.55 % | **94.03 %** |
| DataBar Omnidirectional | 100 % | 38.06 % | POSTNET / PLANET | 91.79 / 90.08 % | - |
| DataBar Stacked | **40.30 %** | 8.21 % | Intelligent Mail | 91.04 % | - |
| DataBar Stacked Omni | 100 % | 70.15 % | Royal Mail / KIX | 85.82 / 91.04 % | - |
| DataBar Limited | 99.25 % | 23.88 % | Japan / Australia Post | 91.04 / 90.30 % | - |
| DataBar Expanded | 99.15 % | 59.83 % | DotCode | 95.52 % | - |
| DataBar Exp. Stacked | 99.17 % | 63.64 % | Han Xin / MaxiCode | 94.03 / 94.03 % | - / 0 % |

"-": zxing-cpp 3.2.2 has no reader for the type. Its MaxiCode reader is made for upright symbols that fill the image. This
run had every type switched on, also those that are off by default.

**Time per frame, default types on**, measured before the search for small modules was added (see Limits for frames without
a code), image in pinned host memory, three runs of 400 iterations, both image sizes:

| Frames | P50 | P95 |
|---|---|---|
| 1-10 codes | 0.55-0.58 ms | **1.04-1.15 ms** |
| 20 codes | 0.94-1.06 ms | **1.10-1.34 ms** |
| Clutter without a code | 2.06-2.23 ms | **3.74-4.81 ms** |
| Worst clutter frame | 3.47-3.71 ms | **3.70-4.21 ms** |

Every type costs time, so switch off what you do not need. P95 (first row: three runs, others: one):

| Types on | 1-10 codes | 20 codes |
|---|---|---|
| Default types | 1.04-1.15 ms | 1.10-1.34 ms |
| Default without PDF417 and MicroPDF417 | 0.69-0.93 ms | 0.87-0.88 ms |
| Also without Micro QR, rMQR and Aztec | 0.69-0.93 ms | 0.87-0.92 ms |

Throughput with two overlapping frames was at least 2,270 FPS. The types that are off by default take several milliseconds
more when all of them are switched on.

**Time per frame, DataMatrix only**, P95, slower of the two image sizes:

| Frames | Recovery on, one run | Recovery off (worst of 3 runs) |
|---|---|---|
| 1-10 codes | 0.64 ms | 0.67 ms |
| 20 codes | 0.80 ms | 0.81 ms |
| Industrial stress | 0.89 ms | 0.82 ms |
| Worst clutter frame, no code | **4.97 ms** | 0.87 ms |

The first three rows differ by normal variation between runs.

**Very small modules** (1.6-4 px, 10x10 to 26x26), 120 synthetic frames with 1,195 codes from a seed not used for tuning. A third
of the frames show film-wrapped stacks of 15-24 boxes. No false reads:

| Codes | This project, `setSmallCodes(30)` and `setRecovery(30)` | Without the small-module search | zxing-cpp |
|---|---|---|---|
| Single, any angle | **94.74 %** | 85.09 % | 76.32 % |
| Single, under glare and film | **96.24 %** | 86.85 % | 72.77 % |
| Film-wrapped stacks | **99.07 %** | 87.93 % | 67.37 % |

One real photo of a film-wrapped stack (20 boxes, 2 px per module, white on black): **14 of 20** codes read in 500 of 500 runs,
7-9 ms per frame (zxing-cpp: none). With other random grid shifts the same search averaged about 13. The rest lies under
reflections. This photo was used during development, so it is an example and not an independent test. It is not in the
repository.

**Real photos.** Six phone photos of cartons, scaled to at most 2048x1200: 6 of 6 read in 500 of 500 runs each
(zxing-cpp: 1 of 6). They show three different codes, one of them with a smeared finder bar, so this is a small
sample. The photos are not in the repository, and their payloads are removed from `results/photos.txt`.

[REPORT.md](REPORT.md) has the full tables, method, design and missed codes. Raw output is in [results/](results).

## Limits

- **One frame in twenty takes longer than 1 ms** with the default types on, and most frames without any code do. The
  tables above show what fewer types save.
- **Frames where nothing is read take longer**, because recovery and the search for small modules run there: P95 7.8 ms for
  code-free clutter with DataMatrix alone (it was about 5 ms before that search was added), 9.7 ms with the default types.
  `setSmallCodes(0)` and `setRecovery(0)` turn them off; DataMatrix alone then stays below 1 ms.
- Small modules: below 2 px about 13 % of the test codes were missed. Codes of 32x32 and larger, rectangles and mirrored
  codes are not covered by that search. It was tested on one real photo only; all other tests of it are synthetic.
- **Every type except DataMatrix was only tested on synthetic images**, not on real photos yet.
- **Aztec, rMQR and DMRE are read less often than by zxing-cpp.** Aztec misses about one code in six, some of them undamaged.
- EAN, UPC, Code 39 and ITF have weak or no checks of their own, so they need two scan lines that agree (UPC-E: three).
  Scan lines are about 14 px apart, so very low bars can be missed (not measured). Aztec runes are
  not read, nor are Codabar codes with fewer than three characters between start and stop.
- **PDF417 takes longer than the other types**: about 1 ms for a small symbol, 2-5 ms for several large
  ones in one frame. It needs
  about 2.5 px per module and rows of the usual three modules (MicroPDF417: two). Macro PDF417 parts are returned one
  by one, without their numbers.
- rMQR strips 99 or 139 modules long are missed more often than the others.
- The longest DMRE shapes, 8x120 and 8x144, are missed about half of the time.
- DataBar Stacked (the type with rows only 5 and 7 modules high) needs about 5 px per module, and even then some are
  missed. The other DataBar types do not have this limit.
- A Pharmacode needs at least 6 bars of both widths. It looks the same from both ends, so it is read from left to right
  in the image; a code that is upside down gives another number. Check digits of MSI and Code 11 stay in the text.
- MaxiCode needs hexagons of 2.5 px and takes about 2.3 ms of CPU time per code. Noise and hard shadows cost reads. Parts of
  a message split over several symbols are returned singly, without their number.
- DotCode needs dots of about 2.5 px. In images full of small spots its grid search takes several milliseconds of CPU time.
- Han Xin needs modules of 2.5 px and three of its four corners. Chinese text is returned in GB 18030, as it is in the symbol.
- Postal codes need bars of about 3 px. KIX looks valid from both ends and is read from left to right in the image. Check
  digits are verified and left out. An Australia Post customer text that is also a valid digit code is returned as digits.
- UPC-A and UPC-E are returned as 13 digits, as zxing-cpp does.
- **Pauses between frames cost time.** An idle GPU lowers its clocks after about 10 s, and a frame then takes about 6 ms instead of
  0.65 ms. The keep-awake job (on by default, Windows only) brings that to about 1.2 ms, not to the back-to-back time.
- Images above 8000 px are not supported, and modules larger than about 40 px are read unreliably. Scale such
  images down first.
- A borderline code can be found in one run and missed in the next.
- Tested on one GPU, on Windows only.

## Build

Needs Windows, Visual Studio 2022 Build Tools (C++ with CMake) in the default folder, CUDA 12.8, a CPU with AVX2
and Git. The first build downloads zxing-cpp, which only the tests use.

```powershell
.\build.bat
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

## Use

Link the CMake target `cuda_code_reader`:

```cpp
#include "cuda_code_reader.h"
#include <cstdio>

void read(const uint8_t* image, int width, int height, int pitch) {
    using namespace cuda_code_reader;
    PipelineContext reader(width, height);   // create once per image size and keep it
    reader.setFormats(formatBit(Format::DataMatrix) | formatBit(Format::QRCode) | formatBit(Format::Code128));
    const auto& frame = reader.process(image, width, height, pitch);
    for (const auto& code : frame.codes) {
        float x, y;
        code.center(x, y);
        printf("%s%.*s at %.0f, %.0f\n", code.aim(), int(code.text().size()), code.text().data(), x, y);
    }
}
```

- `setFormats` limits the search to the types you need. Without it, `kDefaultFormats` are searched for. `code.format()` tells
  which type was read.
- `process` copies the image first. To avoid the copy, write into `hostInput(slot)` (or `deviceInput(slot)` on the
  GPU), then call `submitHost(slot)` (or `submitDevice(slot)`) and `wait(slot)`.
- With two slots, one frame can be filled while the other is processed.
- `setRecovery(n)` runs the second DataMatrix pass on frames with fewer than `n` codes. The default is 1. If you expect four
  codes, use 4, so that one damaged code among good ones is searched for too.
- `setSmallCodes(n)` searches frames with fewer than `n` codes for very small modules. The default is 1. **For a stack of boxes set
  it and `setRecovery` to the number of codes you expect**; otherwise the search stops once anything was read.
- `setKeepAwake(ms)` keeps the GPU fast during pauses with a tiny Direct3D 11 job every `ms` milliseconds. The default is 5. It
  draws about 1 W more on the test laptop; 0 turns it off.
- A context is not thread safe. Use one per thread.

## How it works

The steps for DataMatrix; QR and linear codes share step 1 and then run beside the rest on the GPU.

1. **Pyramid:** the GPU reads the image from pinned memory and builds 1/2, 1/4 and 1/8 levels.
2. **Finder:** edges grow into lines, lines pair into L corners, and the two dotted sides are checked.
3. **Sampling:** all sizes are scored, the four corners are refined, and every module gets a soft value.
4. **Decoding:** the CPU runs Reed-Solomon and GS1 parsing, and rejects results that random modules could produce.
5. **Recovery:** if too few codes were read, steps 2 and 3 run again from single intact bars.
6. **Small modules:** if still too few, the image is evened out locally and searched for L corners at the angle of the texture.
   Many slightly shifted grids are tried, with Reed-Solomon on the GPU to pick the right one. Codes already read then help:
   their shape shows where to look, and what they have in common (product, date, lot) counts as known for the others.

**QR:** edges whose profile reads 1:1:3:1:1 give the corner squares, triples of them give the grid, the timing pattern
gives the version, and the grid is fitted to all fixed patterns before sampling.
**Linear:** areas whose edges all point the same way get scan lines across the bars; the CPU decodes the bar widths and
compares neighbouring lines. It does so while the GPU is still busy with the other types.

| Folder | Content |
|---|---|
| `include/` | public API |
| `src/kernels/`, `src/pipeline.cu` | GPU stages and scheduling |
| `src/decoder/` | Reed-Solomon, DataMatrix, QR, linear and GS1 decoding |
| `tests/` | unit tests, benchmarks, test image generator, diagnostics |
| `results/` | raw benchmark output |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Photos of damaged or badly printed codes are the most useful contribution.

## Thanks

- [zxing-cpp](https://github.com/zxing-cpp/zxing-cpp) (Apache 2.0): the comparison decoder and, through its writer,
  the source of independent test symbols.
- [Zint](https://github.com/zint/zint) and its authors: the barcode generator inside that writer.
- PVSCodeReader: showed that codes with a smeared finder bar can be read. Two ideas in the recovery pass come from it,
  and the search for very small modules follows its approach.
- [OpenCV](https://opencv.org), [NumPy](https://numpy.org) and [Pillow](https://python-pillow.org): used to make
  the test images.
- NVIDIA CUDA: the platform everything runs on.
- Claude Code by Anthropic: wrote the code and documentation, directed by the repository owner.

## License

Copyright 2026 demhack012. Licensed under the [Apache License 2.0](LICENSE).
