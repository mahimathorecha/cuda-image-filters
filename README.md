\# CUDA Image Filters: CPU vs GPU



A learning project comparing CPU and CUDA implementations of image-processing filters on an NVIDIA GeForce GTX 1650.



\## Filters



\- Grayscale conversion

\- 3×3 box blur

\- 7×7 box blur

\- Sobel edge detection using the L1 magnitude: `|Gx| + |Gy|`

\- A shared-memory tiled implementation of the 3×3 and 7×7 box blurs



Each program compares its GPU output with a CPU reference and saves a grayscale PGM image in `results/`.



\## Hardware and tools



\- GPU: NVIDIA GeForce GTX 1650, 4 GB

\- Operating system: Windows

\- CUDA Toolkit: 13.5

\- Compiler: Microsoft Visual C++ from Visual Studio Community 2026

\- GPU target: `sm\_75`



\## Build and run



Open a Visual Studio 2026 Developer Command Prompt configured for x64, then run these commands from the project folder:



```cmd

nvcc -arch=sm\_75 src\\grayscale.cu -o grayscale.exe

grayscale.exe



nvcc -arch=sm\_75 src\\box\_blur.cu -o box\_blur.exe

box\_blur.exe



nvcc -arch=sm\_75 src\\box\_blur\_tiled.cu -o box\_blur\_tiled.exe

box\_blur\_tiled.exe



nvcc -arch=sm\_75 src\\sobel.cu -o sobel.exe

sobel.exe



nvcc -arch=sm\_75 src\\box\_blur\_7x7.cu -o box\_blur\_7x7.exe

box\_blur\_7x7.exe



nvcc -arch=sm\_75 src\\box\_blur\_7x7\_tiled.cu -o box\_blur\_7x7\_tiled.exe

box\_blur\_7x7\_tiled.exe

