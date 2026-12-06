#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
#include <chrono>

#define TILE_SIZE 16
#define RADIUS 3
#define SHARED_SIZE (TILE_SIZE + 2 * RADIUS)

void checkCuda(cudaError_t result) {
    if (result != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(result));
        exit(1);
    }
}

__global__ void boxBlur7x7TiledKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height
) {
    __shared__ unsigned char tile[SHARED_SIZE][SHARED_SIZE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int sharedElements = SHARED_SIZE * SHARED_SIZE;

    // Cooperatively load the tile and its 3-pixel border.
    for (int index = ty * TILE_SIZE + tx;
         index < sharedElements;
         index += TILE_SIZE * TILE_SIZE) {
        int sx = index % SHARED_SIZE;
        int sy = index / SHARED_SIZE;

        int gx = blockIdx.x * TILE_SIZE + sx - RADIUS;
        int gy = blockIdx.y * TILE_SIZE + sy - RADIUS;

        if (gx < 0) gx = 0;
        if (gx >= width) gx = width - 1;
        if (gy < 0) gy = 0;
        if (gy >= height) gy = height - 1;

        tile[sy][sx] = input[gy * width + gx];
    }

    __syncthreads();

    int x = blockIdx.x * TILE_SIZE + tx;
    int y = blockIdx.y * TILE_SIZE + ty;

    if (x < width && y < height) {
        int sum = 0;

        for (int dy = -RADIUS; dy <= RADIUS; dy++) {
            for (int dx = -RADIUS; dx <= RADIUS; dx++) {
                sum += tile[ty + dy + RADIUS][tx + dx + RADIUS];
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

    // CPU reference 7x7 blur.
    auto cpuStart = std::chrono::high_resolution_clock::now();

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int sum = 0;

            for (int dy = -RADIUS; dy <= RADIUS; dy++) {
                for (int dx = -RADIUS; dx <= RADIUS; dx++) {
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

    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
    dim3 blocks(
        (width + TILE_SIZE - 1) / TILE_SIZE,
        (height + TILE_SIZE - 1) / TILE_SIZE
    );

    checkCuda(cudaEventRecord(kernelStart));
    boxBlur7x7TiledKernel<<<blocks, threadsPerBlock>>>(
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

    // Compare tiled GPU output with the CPU reference.
    int mismatches = 0;
    for (int i = 0; i < totalPixels; i++) {
        if (cpuOutput[i] != gpuOutput[i]) {
            mismatches++;
        }
    }

    // Save the tiled GPU result as a PGM image.
    std::ofstream image(
        "results\\box_blur_7x7_tiled_gpu.pgm",
        std::ios::binary
    );
    image << "P5\n" << width << " " << height << "\n255\n";
    image.write(
        reinterpret_cast<const char*>(gpuOutput.data()),
        gpuOutput.size()
    );
    image.close();

    printf("Filter: 7x7 box blur using shared memory\n");
    printf("Tile size: %d x %d; shared tile: %d x %d\n",
           TILE_SIZE, TILE_SIZE, SHARED_SIZE, SHARED_SIZE);
    printf("Image size: %d x %d\n", width, height);
    printf("CPU time: %.3f ms\n", cpuMs);
    printf("GPU kernel time: %.3f ms\n", kernelMs);
    printf("GPU total time including memory transfers: %.3f ms\n", gpuTotalMs);
    printf("Pixel mismatches: %d\n", mismatches);
    printf("Saved image: results\\box_blur_7x7_tiled_gpu.pgm\n");

    cudaEventDestroy(kernelStart);
    cudaEventDestroy(kernelEnd);
    cudaFree(deviceInput);
    cudaFree(deviceOutput);

    return mismatches == 0 ? 0 : 2;
}
