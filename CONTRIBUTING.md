# Contributing

## Report a missed or wrong read

Open an issue with:

- the original image, not a screenshot, and the expected payload if you know it
- whether the code is missed or read wrongly (wrong reads are the most serious)
- GPU, driver and CUDA version

Real product codes can contain serial numbers. Share only images you are allowed to share.

## Change the code

1. Create a branch and keep each change to one topic.
2. Build, then run all three tests. They must report 0 failures.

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
3. If the change can affect reads or speed, run the benchmarks before and after it. Section 10 of
   [REPORT.md](REPORT.md) shows how to create the test images (about 900 MB per set).

   ```powershell
   .\build\benchmark_24mp.exe --data data\dev --engine cuda --accuracy
   ```
   ```powershell
   .\build\benchmark_24mp.exe --data data\dev --engine cuda --latency --iters 1000
   ```
   For QR and linear codes, create `data\mdev` as in section 10 of the report and add `--formats all`. The
   other types have their own generator, `tests\generate_more_dataset.py --kinds aztec,pdf417`; use `--formats every` with it.
   Test symbols come from Zint (`build\zintref.dll`), never from code of this project.
4. Open a pull request with both results and the GPU used.

## Rules the project depends on

- **No false reads.** A change that adds one is not accepted, whatever it gains elsewhere.
- **No hints.** The detector gets only the image, width, height and pitch, never data from the test generator.
- **Full resolution is always searched.** Smaller levels are an addition.
- **No memory allocation per frame**, and no waiting for the GPU in the middle of a pass.
- **Tune on `data/dev` only.** Use a new seed for numbers you report.
- **Measure speed with nothing else running.** GPU clocks change results a lot.

## License

Contributions are accepted under the [Apache License 2.0](LICENSE), the license of this project.
