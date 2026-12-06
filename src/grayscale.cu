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

__global__ void grayscaleKernel(
    const uchar3* input,
    unsigned char* output,
    int totalPixels
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < totalPixels) {
        uchar3 pixel = input[i];
       output[i] = static_cast<unsigned char>(
    (299 * pixel.x + 587 * pixel.y + 114 * pixel.z + 500) / 1000
);
    }
}

int main() {
    const int width = 1920;
    const int height = 1080;
    const int totalPixels = width * height;

    std::vector<uchar3> input(totalPixels);
    std::vector<unsigned char> cpuOutput(totalPixels);
    std::vector<unsigned char> gpuOutput(totalPixels);

    // Create a colorful test image in memory.
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int i = y * width + x;
            input[i] = make_uchar3(
                (x * 13 + y * 3) % 256,
                (x * 5 + y * 11) % 256,
                (x * 7 + y * 17) % 256
            );
        }
    }

    // CPU grayscale conversion and timing.
    auto cpuStart = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < totalPixels; i++) {
        uchar3 pixel = input[i];
        cpuOutput[i] = static_cast<unsigned char>(
    (299 * pixel.x + 587 * pixel.y + 114 * pixel.z + 500) / 1000
);
    }

    auto cpuEnd = std::chrono::high_resolution_clock::now();
    double cpuMs = std::chrono::duration<double, std::milli>(
        cpuEnd - cpuStart
    ).count();

    // Allocate GPU memory.
    uchar3* deviceInput = nullptr;
    unsigned char* deviceOutput = nullptr;

    checkCuda(cudaMalloc(
        (void**)&deviceInput,
        totalPixels * sizeof(uchar3)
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
        totalPixels * sizeof(uchar3),
        cudaMemcpyHostToDevice
    ));

    int threadsPerBlock = 256;
    int blocks = (totalPixels + threadsPerBlock - 1) / threadsPerBlock;

    checkCuda(cudaEventRecord(kernelStart));
    grayscaleKernel<<<blocks, threadsPerBlock>>>(
        deviceInput,
        deviceOutput,
        totalPixels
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

    // Check that CPU and GPU produced the same pixels.
    int mismatches = 0;
    for (int i = 0; i < totalPixels; i++) {
        if (cpuOutput[i] != gpuOutput[i]) {
            mismatches++;
        }
    }

    // Save the GPU result as a grayscale PGM image.
    std::ofstream image(
        "results\\grayscale_gpu.pgm",
        std::ios::binary
    );
    image << "P5\n" << width << " " << height << "\n255\n";
    image.write(
        reinterpret_cast<const char*>(gpuOutput.data()),
        gpuOutput.size()
    );
    image.close();

    printf("Image size: %d x %d\n", width, height);
    printf("CPU time: %.3f ms\n", cpuMs);
    printf("GPU kernel time: %.3f ms\n", kernelMs);
    printf("GPU total time including memory transfers: %.3f ms\n", gpuTotalMs);
    printf("Pixel mismatches: %d\n", mismatches);
    printf("Saved image: results\\grayscale_gpu.pgm\n");

    cudaEventDestroy(kernelStart);
    cudaEventDestroy(kernelEnd);
    cudaFree(deviceInput);
    cudaFree(deviceOutput);

    return mismatches == 0 ? 0 : 2;
}
