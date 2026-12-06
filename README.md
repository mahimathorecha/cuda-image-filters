# CUDA Image Filters: CPU vs GPU

A CUDA C++ learning project that implements image filters on the CPU and NVIDIA GPU, checks output correctness, and compares a basic blur kernel with a shared-memory tiled kernel.

## Filters

- RGB to grayscale conversion
- 3x3 box blur
- 7x7 box blur
- Sobel edge detection using the L1 magnitude: |Gx| + |Gy|
- Shared-memory tiled versions of the 3x3 and 7x7 box blurs

Each program currently generates a synthetic image in memory, compares CPU and GPU outputs, and saves a grayscale PGM output in results/.

## Hardware and tools

- GPU: NVIDIA GeForce GTX 1650, 4 GB
- OS: Windows
- CUDA Toolkit: 13.5
- Host compiler: MSVC from Visual Studio Community 2026
- GPU architecture target: sm_75

## Build and run

Use an x64 Visual Studio Developer Command Prompt from the project root:

```cmd
nvcc -arch=sm_75 src\grayscale.cu -o grayscale.exe
grayscale.exe

nvcc -arch=sm_75 src\box_blur.cu -o box_blur.exe
box_blur.exe

nvcc -arch=sm_75 src\box_blur_tiled.cu -o box_blur_tiled.exe
box_blur_tiled.exe

nvcc -arch=sm_75 src\sobel.cu -o sobel.exe
sobel.exe

nvcc -arch=sm_75 src\box_blur_7x7.cu -o box_blur_7x7.exe
box_blur_7x7.exe

nvcc -arch=sm_75 src\box_blur_7x7_tiled.cu -o box_blur_7x7_tiled.exe
box_blur_7x7_tiled.exe
```

## Benchmark results

The blur programs were each run five times on a generated 1920x1080 grayscale input. The CSV contains median timings.

| Filter | Version | Median kernel (ms) | Median GPU total, including transfers (ms) | Mismatches |
|---|---|---:|---:|---:|
| 3x3 box blur | Basic | 0.317 | 1.606 | 0 |
| 3x3 box blur | Shared memory | 0.351 | 1.591 | 0 |
| 7x7 box blur | Basic | 0.844 | 2.093 | 0 |
| 7x7 box blur | Shared memory | 0.623 | 1.884 | 0 |

For the 7x7 blur, shared memory reduced the median kernel time by about 26% and total GPU time by about 10% in these runs. For the 3x3 blur, shared memory did not reduce kernel time. These measurements are specific to this laptop and workload.

## Timing notes

- CPU time measures the CPU filter loop.
- GPU kernel time is measured with CUDA events.
- GPU total time includes host-to-device transfer, kernel execution, and device-to-host transfer; it excludes allocation and initial setup.
- The current programs use generated test images and do not yet load photographs from disk.
- Treat these as local benchmark results, not universal performance claims.

## Output files

The programs write PGM images to results/, including grayscale_gpu.pgm, box_blur_gpu.pgm, box_blur_tiled_gpu.pgm, sobel_gpu.pgm, box_blur_7x7_gpu.pgm, and box_blur_7x7_tiled_gpu.pgm.

## Next improvements

- Add loading for real PGM or PPM image files.
- Add in-process warm-up and repeated timing.
- Benchmark multiple image sizes and tile dimensions.
- Use a GPU profiler to inspect memory behavior and occupancy.

## Blur a real PGM image

`src/box_blur_pgm.cu` reads a grayscale PGM image from `images/sample.pgm`, applies a 3x3 box blur on the CPU and GPU, compares the results, and saves the GPU output as `results/box_blur_real_gpu.pgm`.

The sample image and generated output are excluded from Git. To try this program, place your own binary P5 PGM image at `images/sample.pgm`.

Build and run from the project folder in the Visual Studio Developer Command Prompt:

```cmd
nvcc -arch=sm_75 src\box_blur_pgm.cu -o box_blur_pgm.exe
box_blur_pgm.exe

## Separable 7x7 box blur

This version uses two GPU passes: one sums horizontal neighbors, and the next sums vertical neighbors. It keeps intermediate sums in an integer buffer and divides once at the end. The result matched the direct CPU 7x7 reference with zero pixel mismatches.

On my GTX 1650, across five runs at 1920x1080, the median GPU kernel time was 0.472 ms and median total time including transfers was 1.901 ms. The kernel time was lower than the basic and shared-memory versions, but total time was about the same as the shared-memory version. These measurements are specific to this laptop and may vary.

## CUDA block-shape profiling experiment

Nsight Compute flagged inefficient global-memory access in the initial 16x16 block configuration. I changed the block to 32x8, keeping 256 threads per block so each warp covers 32 adjacent x positions.

| Configuration | Median kernel time | Median total time | Pixel mismatches |
|---|---:|---:|---:|
| 16x16 | 0.472 ms | 1.901 ms | 0 |
| 32x8 | 0.453 ms | 1.974 ms | 0 |

In the Nsight Compute profile for `horizontalPass`, excessive global-memory sectors decreased from 54% to 35%, and average bytes used per sector increased from 11.2 to 17.3 out of 32. The kernel median improved slightly, while total time did not improve in these runs. The profiler’s estimated speedups are potential upper bounds, not measured application speedups.
