# CUDA Image Filters: CPU vs GPU

A CUDA C++ project comparing CPU and NVIDIA GPU implementations of common image filters. It includes correctness checks, timing measurements, shared-memory tiling, a separable blur, and Nsight Compute profiling.

## Filters and implementations

- RGB to grayscale conversion.
- 3x3 box blur: basic and shared-memory tiled.
- 7x7 box blur: basic, shared-memory tiled, and separable two-pass.
- Sobel edge detection using the L1 magnitude: |Gx| + |Gy|.
- 3x3 box blur that reads a grayscale PGM image from disk.

The benchmark programs generate a deterministic 1920x1080 grayscale image in memory. The PGM program reads an 8-bit binary P5 image from `images/sample.pgm`; that input image is not included in the repository.

## Hardware and tools

- GPU: NVIDIA GeForce GTX 1650, 4 GB
- OS: Windows
- CUDA Toolkit: 13.5
- Host compiler: MSVC from Visual Studio Community 2026
- GPU architecture target: `sm_75`

The build commands below assume an x64 Visual Studio Developer Command Prompt, opened in the repository root. Change the architecture flag if compiling for a different GPU.

## Build and run

Compile and run the synthetic-image programs:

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

nvcc -arch=sm_75 src\box_blur_7x7_separable.cu -o box_blur_7x7_separable.exe
box_blur_7x7_separable.exe
```

To run the PGM example, place your own binary P5 grayscale image with maximum value 255 at `images/sample.pgm`, then run:

```cmd
nvcc -arch=sm_75 src\box_blur_pgm.cu -o box_blur_pgm.exe
box_blur_pgm.exe
```

It saves the blurred image to `results/box_blur_real_gpu.pgm`. The example uses a fixed input path; the image is ignored by Git and must be supplied locally.

## Benchmark results

The synthetic-image blur programs were run five times at 1920x1080. The table reports the median kernel time and median GPU total time, including host-to-device and device-to-host transfers. All versions produced zero pixel mismatches against their CPU references.

| Filter | Version | Median kernel (ms) | Median GPU total (ms) | Mismatches |
|---|---|---:|---:|---:|
| 3x3 box blur | Basic | 0.317 | 1.606 | 0 |
| 3x3 box blur | Shared memory | 0.351 | 1.591 | 0 |
| 7x7 box blur | Basic | 0.844 | 2.093 | 0 |
| 7x7 box blur | Shared memory | 0.623 | 1.884 | 0 |
| 7x7 box blur | Separable, 16x16 block | 0.472 | 1.901 | 0 |
| 7x7 box blur | Separable, 32x8 block | 0.453 | 1.974 | 0 |

For the 7x7 blur, the shared-memory kernel reduced median kernel time by about 26% compared with the basic kernel in these runs. The 32x8 separable configuration had a slightly lower median kernel time than the 16x16 configuration, but its measured total time was higher. The small timing differences are specific to this laptop and workload.

## Nsight Compute profiling

A full Nsight Compute profile of the separable blur identified inefficient global-memory access with the initial 16x16 block. Changing the block to 32x8 kept 256 threads per block and improved the reported access pattern for the horizontal pass:

- Excessive global-memory sectors: 54% to 35%.
- Average bytes used per sector: 11.2 to 17.3 of 32 bytes.

The profile also showed a modest kernel-time improvement, while the five-run application total did not improve. Nsight's estimated speedup is a potential upper bound, not a measured application speedup. Profiling replay times are not used as benchmark timings.

## Timing and output notes

- CPU time measures the CPU filter loop.
- GPU kernel time is measured with CUDA events.
- GPU total time includes the copies and kernel work, but excludes GPU memory allocation and initial setup.
- Synthetic programs save their output PGM files in `results/`.
- The real-image input and its generated output are excluded from Git.
- Results are measurements from this GTX 1650 laptop, not universal performance claims.

## Possible next improvements

- Add command-line input paths and image dimensions to the file-based filter.
- Benchmark several image sizes and additional block shapes with repeatable in-process timing and warm-up.
- Add a build script or CMake configuration for easier setup.
- Extend the correctness checks to a small automated regression suite.
