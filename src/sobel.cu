#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
#include <chrono>

void checkCuda(cudaError_t result) {
    if (result != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(result));
        exit(1);
    }
}

__global__ void sobelKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int xm = (x > 0) ? x - 1 : 0;
        int xp = (x < width - 1) ? x + 1 : width - 1;
        int ym = (y > 0) ? y - 1 : 0;
        int yp = (y < height - 1) ? y + 1 : height - 1;

        int tl = input[ym * width + xm];
        int tm = input[ym * width + x];
        int tr = input[ym * width + xp];
        int ml = input[y * width + xm];
        int mr = input[y * width + xp];
        int bl = input[yp * width + xm];
        int bm = input[yp * width + x];
        int br = input[yp * width + xp];

        int gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
        int gy = -tl - 2 * tm - tr + bl + 2 * bm + br;

        int magnitude = abs(gx) + abs(gy);
        if (magnitude > 255) magnitude = 255;

        output[y * width + x] =
            static_cast<unsigned char>(magnitude);
    }
}

int main() {
    const int width = 1920;
    const int height = 1080;
    const int totalPixels = width * height;

    std::vector<unsigned char> input(totalPixels);
    std::vector<unsigned char> cpuOutput(totalPixels);
    std::vector<unsigned char> gpuOutput(totalPixels);

    // Create a grayscale test image in memory.
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            input[y * width + x] =
                static_cast<unsigned char>((x * 7 + y * 13) % 256);
        }
    }

    // CPU Sobel edge detection and timing.
    auto cpuStart = std::chrono::high_resolution_clock::now();

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int xm = (x > 0) ? x - 1 : 0;
            int xp = (x < width - 1) ? x + 1 : width - 1;
            int ym = (y > 0) ? y - 1 : 0;
            int yp = (y < height - 1) ? y + 1 : height - 1;

            int tl = input[ym * width + xm];
            int tm = input[ym * width + x];
            int tr = input[ym * width + xp];
            int ml = input[y * width + xm];
            int mr = input[y * width + xp];
            int bl = input[yp * width + xm];
            int bm = input[yp * width + x];
            int br = input[yp * width + xp];

            int gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
            int gy = -tl - 2 * tm - tr + bl + 2 * bm + br;

            int magnitude = abs(gx) + abs(gy);
            if (magnitude > 255) magnitude = 255;

            cpuOutput[y * width + x] =
                static_cast<unsigned char>(magnitude);
        }
    }

    auto cpuEnd = std::chrono::high_resolution_clock::now();
    double cpuMs = std::chrono::duration<double, std::milli>(
        cpuEnd - cpuStart
    ).count();

    // Allocate GPU memory.
    unsigned char* deviceInput = nullptr;
    unsigned char* deviceOutput = nullptr;

    checkCuda(cudaMalloc(
        (void**)&deviceInput,
        totalPixels * sizeof(unsigned char)
    ));
    checkCuda(cudaMalloc(
        (void**)&deviceOutput,
        totalPixels * sizeof(unsigned char)
    ));

    cudaEvent_t kernelStart, kernelEnd;
    checkCuda(cudaEventCreate(&kernelStart));
    checkCuda(cudaEventCreate(&kernelEnd));

    auto gpuStart = std::chrono::high_resolution_clock::now();

    checkCuda(cudaMemcpy(
        deviceInput,
        input.data(),
        totalPixels * sizeof(unsigned char),
        cudaMemcpyHostToDevice
    ));

    dim3 threadsPerBlock(16, 16);
    dim3 blocks(
        (width + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (height + threadsPerBlock.y - 1) / threadsPerBlock.y
    );

    checkCuda(cudaEventRecord(kernelStart));
    sobelKernel<<<blocks, threadsPerBlock>>>(
        deviceInput,
        deviceOutput,
        width,
        height
    );
    checkCuda(cudaGetLastError());
    checkCuda(cudaEventRecord(kernelEnd));
    checkCuda(cudaEventSynchronize(kernelEnd));

    float kernelMs = 0.0f;
    checkCuda(cudaEventElapsedTime(&kernelMs, kernelStart, kernelEnd));

    checkCuda(cudaMemcpy(
        gpuOutput.data(),
        deviceOutput,
        totalPixels * sizeof(unsigned char),
        cudaMemcpyDeviceToHost
    ));

    auto gpuEnd = std::chrono::high_resolution_clock::now();
    double gpuTotalMs = std::chrono::duration<double, std::milli>(
        gpuEnd - gpuStart
    ).count();

    // Compare CPU and GPU output.
    int mismatches = 0;
    for (int i = 0; i < totalPixels; i++) {
        if (cpuOutput[i] != gpuOutput[i]) {
            mismatches++;
        }
    }

    // Save the GPU edge map as a PGM image.
    std::ofstream image(
        "results\\sobel_gpu.pgm",
        std::ios::binary
    );
    image << "P5\n" << width << " " << height << "\n255\n";
    image.write(
        reinterpret_cast<const char*>(gpuOutput.data()),
        gpuOutput.size()
    );
    image.close();

    printf("Filter: Sobel edge detection (L1 magnitude)\n");
    printf("Image size: %d x %d\n", width, height);
    printf("CPU time: %.3f ms\n", cpuMs);
    printf("GPU kernel time: %.3f ms\n", kernelMs);
    printf("GPU total time including memory transfers: %.3f ms\n", gpuTotalMs);
    printf("Pixel mismatches: %d\n", mismatches);
    printf("Saved image: results\\sobel_gpu.pgm\n");

    cudaEventDestroy(kernelStart);
    cudaEventDestroy(kernelEnd);
    cudaFree(deviceInput);
    cudaFree(deviceOutput);

    return mismatches == 0 ? 0 : 2;
}
