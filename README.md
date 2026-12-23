# CUDA GS1 DataMatrix decoder

Finds and decodes GS1 DataMatrix codes (ISO/IEC 16022 ECC 200) in 8-bit gray camera frames on an NVIDIA GPU.
Written in CUDA and C++20 for 2.4 MP images (2048x1200 and 1936x1216). A frame with 1-10 codes typically takes
about 0.5 ms on a laptop RTX 2050, including the transfer to the GPU.

- All 30 ECC 200 sizes, any rotation, dark on light or light on dark, mirrored, many codes per frame.
- Input is only the image, its size and its pitch. No regions, sizes or code counts are needed.
- Reads codes with one damaged finder bar through a second GPU pass (recovery, on by default).
- Reports the GS1 flag (`]d2`), corner positions and error-correction statistics.

## Results

Measured on an RTX 2050 Laptop (4 GB) and a Core i7-13620H under Windows 11, against zxing-cpp 3.2.2 (default
options, single thread). A code counts only if its payload matches byte for byte.

**Accuracy**, 383 synthetic frames with 1,468 codes. These figures are with recovery off; with the default
settings the three CUDA percentages came out the same.

| Test set | Codes | This project | zxing-cpp | False reads |
|---|---|---|---|---|
| Clean and geometric | 587 | **99.83 %** | 99.66 % | 0 |
| Industrial stress (shadow, glare, dot-peen, noise, damage) | 625 | **98.24 %** | 79.20 % | 0 |
| Extra (2.5 px modules, 35° tilt, 50 codes) | 256 | **100 %** | 98.83 % | 0 |

**Time per frame**, image in pinned host memory, P95 of 1,000 iterations, slower of the two image sizes:

| Frames | Recovery on (default) | Recovery off (worst of 3 runs) |
|---|---|---|
| 1-10 codes | 0.57 ms | 0.66 ms |
| 20 codes | 0.69 ms | 0.79 ms |
| Industrial stress | 0.75 ms | 0.85 ms |
| Worst clutter frame, no code | **4.88 ms** | 0.90 ms |

The first three rows differ by normal variation between runs. Throughput with two overlapping frames is above
2,700 FPS.

**Real photos.** Six phone photos of cartons, scaled to at most 2048x1200: 6 of 6 read in 500 of 500 runs each
(zxing-cpp: 1 of 6). They show three different codes, one of them with a smeared finder bar, so this is a small
sample. The photos are not in the repository, and their payloads are removed from `results/photos.txt`.

[REPORT.md](REPORT.md) has the full tables, method, design and missed codes. Raw output is in [results/](results).

## Limits

- **Code-free clutter takes longer than 1 ms** with recovery on. `setRecovery(0)` avoids that.
- **An idle GPU is slower.** With 20 ms or more between frames it lowers its clocks and a frame takes 3-5 ms.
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
.\build\test_pyramid.exe
```

## Use

Link the CMake target `cuda_gs1_dm`:

```cpp
#include "cuda_gs1_dm.h"
#include <cstdio>

void read(const uint8_t* image, int width, int height, int pitch) {
    cuda_gs1_dm::PipelineContext reader(width, height);   // create once per image size and keep it
    const auto& frame = reader.process(image, width, height, pitch);
    for (const auto& code : frame.codes) {
        float x, y;
        code.center(x, y);
        printf("%s%.*s at %.0f, %.0f\n", code.aim(), int(code.text().size()), code.text().data(), x, y);
    }
}
```

- `process` copies the image first. To avoid the copy, write into `hostInput(slot)` (or `deviceInput(slot)` on the
  GPU), then call `submitHost(slot)` (or `submitDevice(slot)`) and `wait(slot)`.
- With two slots, one frame can be filled while the other is processed.
- `setRecovery(n)` runs the second pass on frames with fewer than `n` codes. The default is 1. If you expect four
  codes, use 4, so that one damaged code among good ones is searched for too.
- A context is not thread safe. Use one per thread.

## How it works

1. **Pyramid:** the GPU reads the image from pinned memory and builds 1/2, 1/4 and 1/8 levels.
2. **Finder:** edges grow into lines, lines pair into L corners, and the two dotted sides are checked.
3. **Sampling:** all sizes are scored, the four corners are refined, and every module gets a soft value.
4. **Decoding:** the CPU runs Reed-Solomon and GS1 parsing, and rejects results that random modules could produce.
5. **Recovery:** if too few codes were read, steps 2 and 3 run again from single intact bars.

| Folder | Content |
|---|---|
| `include/` | public API |
| `src/kernels/`, `src/pipeline.cu` | GPU stages and scheduling |
| `src/decoder/` | Reed-Solomon, codeword and GS1 decoding |
| `tests/` | unit tests, benchmarks, test image generator, diagnostics |
| `results/` | raw benchmark output |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Photos of damaged or badly printed codes are the most useful contribution.

## Thanks

- [zxing-cpp](https://github.com/zxing-cpp/zxing-cpp) (Apache 2.0): the comparison decoder and, through its writer,
  the source of independent test symbols.
- [Zint](https://github.com/zint/zint) and its authors: the barcode generator inside that writer.
- PVSCodeReader: showed that codes with a smeared finder bar can be read. Two ideas in the recovery pass come from it.
- [OpenCV](https://opencv.org), [NumPy](https://numpy.org) and [Pillow](https://python-pillow.org): used to make
  the test images.
- NVIDIA CUDA: the platform everything runs on.
- Claude Code by Anthropic: wrote the code and documentation, directed by the repository owner.

## License

Copyright 2026 demhack012. Licensed under the [Apache License 2.0](LICENSE).
