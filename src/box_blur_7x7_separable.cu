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

__host__ __device__ int clampCoord(int value, int limit) {
    if (value < 0) return 0;
    if (value >= limit) return limit - 1;
    return value;
}

// First pass: add 7 horizontal pixels for each output position.
__global__ void horizontalPass(
    const unsigned char* input,
    int* intermediate,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int sum = 0;

        for (int offset = -3; offset <= 3; offset++) {
            int sampleX = clampCoord(x + offset, width);
            sum += input[y * width + sampleX];
        }

        intermediate[y * width + x] = sum;
    }
}

// Second pass: add 7 vertical sums, then divide by 49.
__global__ void verticalPass(
    const int* intermediate,
    unsigned char* output,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int sum = 0;

        for (int offset = -3; offset <= 3; offset++) {
            int sampleY = clampCoord(y + offset, height);
            sum += intermediate[sampleY * width + x];
        }

        output[y * width + x] =
            static_cast<unsigned char>((sum + 24) / 49);
    }
}

int main() {
    const int width = 1920;
    const int height = 1080;
    const int totalPixels = width * height;

    std::vector<unsigned char> input(totalPixels);
    std::vector<unsigned char> cpuOutput(totalPixels);
    std::vector<unsigned char> gpuOutput(totalPixels);

    // Make a repeatable grayscale test image.
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            input[y * width + x] =
                static_cast<unsigned char>((x * 13 + y * 7) % 256);
        }
    }

    // CPU reference: direct 7x7 blur.
    auto cpuStart = std::chrono::high_resolution_clock::now();

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int sum = 0;

            for (int dy = -3; dy <= 3; dy++) {
                for (int dx = -3; dx <= 3; dx++) {
                    int sampleX = clampCoord(x + dx, width);
                    int sampleY = clampCoord(y + dy, height);
                    sum += input[sampleY * width + sampleX];
                }
            }

            cpuOutput[y * width + x] =
                static_cast<unsigned char>((sum + 24) / 49);
        }
    }

    auto cpuEnd = std::chrono::high_resolution_clock::now();
    double cpuMs = std::chrono::duration<double, std::milli>(
        cpuEnd - cpuStart
    ).count();

    unsigned char* deviceInput = nullptr;
    int* deviceIntermediate = nullptr;
    unsigned char* deviceOutput = nullptr;

    checkCuda(cudaMalloc(
        (void**)&deviceInput,
        totalPixels * sizeof(unsigned char)
    ));
    checkCuda(cudaMalloc(
        (void**)&deviceIntermediate,
        totalPixels * sizeof(int)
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

    dim3 threads(32, 8);
    dim3 blocks(
        (width + threads.x - 1) / threads.x,
        (height + threads.y - 1) / threads.y
    );

    checkCuda(cudaEventRecord(kernelStart));

    horizontalPass<<<blocks, threads>>>(
        deviceInput,
        deviceIntermediate,
        width,
        height
    );
    checkCuda(cudaGetLastError());

    verticalPass<<<blocks, threads>>>(
        deviceIntermediate,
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

    int mismatches = 0;
    for (int i = 0; i < totalPixels; i++) {
        if (cpuOutput[i] != gpuOutput[i]) {
            mismatches++;
        }
    }

    std::ofstream image(
        "results\\box_blur_7x7_separable_gpu.pgm",
        std::ios::binary
    );

    if (!image) {
        printf("Could not open output image. Check that the results folder exists.\n");
        return 1;
    }

    image << "P5\n" << width << " " << height << "\n255\n";
    image.write(
        reinterpret_cast<const char*>(gpuOutput.data()),
        gpuOutput.size()
    );

    printf("Filter: 7x7 box blur using two separable passes\n");
    printf("Image size: %d x %d\n", width, height);
    printf("CPU direct 7x7 time: %.3f ms\n", cpuMs);
    printf("GPU kernel time for both passes: %.3f ms\n", kernelMs);
    printf("GPU total time including transfers: %.3f ms\n", gpuTotalMs);
    printf("Pixel mismatches: %d\n", mismatches);
    printf("Saved image: results\\box_blur_7x7_separable_gpu.pgm\n");

    cudaEventDestroy(kernelStart);
    cudaEventDestroy(kernelEnd);
    cudaFree(deviceInput);
    cudaFree(deviceIntermediate);
    cudaFree(deviceOutput);

    return mismatches == 0 ? 0 : 2;
}
