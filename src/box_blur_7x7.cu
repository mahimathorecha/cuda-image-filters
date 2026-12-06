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

__global__ void boxBlur7x7Kernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int sum = 0;

        for (int dy = -3; dy <= 3; dy++) {
            for (int dx = -3; dx <= 3; dx++) {
                int nx = x + dx;
                int ny = y + dy;

                if (nx < 0) nx = 0;
                if (nx >= width) nx = width - 1;
                if (ny < 0) ny = 0;
                if (ny >= height) ny = height - 1;

                sum += input[ny * width + nx];
            }
        }

        output[y * width + x] =
            static_cast<unsigned char>(sum / 49);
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

    // CPU 7x7 box blur and timing.
    auto cpuStart = std::chrono::high_resolution_clock::now();

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int sum = 0;

            for (int dy = -3; dy <= 3; dy++) {
                for (int dx = -3; dx <= 3; dx++) {
                    int nx = x + dx;
                    int ny = y + dy;

                    if (nx < 0) nx = 0;
                    if (nx >= width) nx = width - 1;
                    if (ny < 0) ny = 0;
                    if (ny >= height) ny = height - 1;

                    sum += input[ny * width + nx];
                }
            }

            cpuOutput[y * width + x] =
                static_cast<unsigned char>(sum / 49);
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
    boxBlur7x7Kernel<<<blocks, threadsPerBlock>>>(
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

    // Save the GPU result as a PGM image.
    std::ofstream image(
        "results\\box_blur_7x7_gpu.pgm",
        std::ios::binary
    );
    image << "P5\n" << width << " " << height << "\n255\n";
    image.write(
        reinterpret_cast<const char*>(gpuOutput.data()),
        gpuOutput.size()
    );
    image.close();

    printf("Filter: 7x7 box blur, basic GPU kernel\n");
    printf("Image size: %d x %d\n", width, height);
    printf("CPU time: %.3f ms\n", cpuMs);
    printf("GPU kernel time: %.3f ms\n", kernelMs);
    printf("GPU total time including memory transfers: %.3f ms\n", gpuTotalMs);
    printf("Pixel mismatches: %d\n", mismatches);
    printf("Saved image: results\\box_blur_7x7_gpu.pgm\n");

    cudaEventDestroy(kernelStart);
    cudaEventDestroy(kernelEnd);
    cudaFree(deviceInput);
    cudaFree(deviceOutput);

    return mismatches == 0 ? 0 : 2;
}
