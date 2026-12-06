#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cctype>
#include <fstream>
#include <string>
#include <vector>
#include <chrono>

void checkCuda(cudaError_t result) {
    if (result != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(result));
        exit(1);
    }
}

bool readToken(std::istream& input, std::string& token) {
    token.clear();
    char ch;

    // Skip whitespace and comments before the next token.
    while (input.get(ch)) {
        if (ch == '#') {
            std::string comment;
            std::getline(input, comment);
            continue;
        }

        if (!std::isspace(static_cast<unsigned char>(ch))) {
            token += ch;
            break;
        }
    }

    if (token.empty()) return false;

    // Read the token and consume its separating whitespace.
    while (input.get(ch)) {
        if (std::isspace(static_cast<unsigned char>(ch))) {
            if (ch == '\r' && input.peek() == '\n') {
                input.get();
            }
            break;
        }

        if (ch == '#') {
            std::string comment;
            std::getline(input, comment);
            break;
        }

        token += ch;
    }

    return true;
}

bool loadPGM(
    const char* path,
    int& width,
    int& height,
    std::vector<unsigned char>& pixels
) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        printf("Could not open input image: %s\n", path);
        return false;
    }

    std::string token;

    if (!readToken(file, token) || token != "P5") {
        printf("Expected a binary PGM image with P5 format.\n");
        return false;
    }

    if (!readToken(file, token)) return false;
    width = std::stoi(token);

    if (!readToken(file, token)) return false;
    height = std::stoi(token);

    if (!readToken(file, token)) return false;
    int maxValue = std::stoi(token);

    if (width <= 0 || height <= 0 || maxValue != 255) {
        printf("Unsupported PGM dimensions or max value.\n");
        return false;
    }

    size_t pixelCount =
        static_cast<size_t>(width) * static_cast<size_t>(height);
    pixels.resize(pixelCount);

    file.read(
        reinterpret_cast<char*>(pixels.data()),
        static_cast<std::streamsize>(pixelCount)
    );

    if (file.gcount() != static_cast<std::streamsize>(pixelCount)) {
        printf("The PGM pixel data is incomplete.\n");
        return false;
    }

    return true;
}

__global__ void boxBlurKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int sum = 0;

        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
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
            static_cast<unsigned char>(sum / 9);
    }
}

int main() {
    const char* inputPath = "images\\sample.pgm";
    const char* outputPath = "results\\box_blur_real_gpu.pgm";

    int width = 0;
    int height = 0;
    std::vector<unsigned char> input;

    if (!loadPGM(inputPath, width, height, input)) {
        return 1;
    }

    size_t pixelCount = input.size();
    std::vector<unsigned char> cpuOutput(pixelCount);
    std::vector<unsigned char> gpuOutput(pixelCount);

    // CPU blur and timing.
    auto cpuStart = std::chrono::high_resolution_clock::now();

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int sum = 0;

            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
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
                static_cast<unsigned char>(sum / 9);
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
        pixelCount * sizeof(unsigned char)
    ));
    checkCuda(cudaMalloc(
        (void**)&deviceOutput,
        pixelCount * sizeof(unsigned char)
    ));

    auto gpuStart = std::chrono::high_resolution_clock::now();

    checkCuda(cudaMemcpy(
        deviceInput,
        input.data(),
        pixelCount * sizeof(unsigned char),
        cudaMemcpyHostToDevice
    ));

    dim3 threadsPerBlock(16, 16);
    dim3 blocks(
        (width + 15) / 16,
        (height + 15) / 16
    );

    boxBlurKernel<<<blocks, threadsPerBlock>>>(
        deviceInput,
        deviceOutput,
        width,
        height
    );
    checkCuda(cudaGetLastError());
    checkCuda(cudaDeviceSynchronize());

    checkCuda(cudaMemcpy(
        gpuOutput.data(),
        deviceOutput,
        pixelCount * sizeof(unsigned char),
        cudaMemcpyDeviceToHost
    ));

    auto gpuEnd = std::chrono::high_resolution_clock::now();
    double gpuTotalMs = std::chrono::duration<double, std::milli>(
        gpuEnd - gpuStart
    ).count();

    // Check CPU and GPU output.
    int mismatches = 0;
    for (size_t i = 0; i < pixelCount; i++) {
        if (cpuOutput[i] != gpuOutput[i]) {
            mismatches++;
        }
    }

    // Save the blurred GPU output as a PGM image.
    std::ofstream output(outputPath, std::ios::binary);
    output << "P5\n" << width << " " << height << "\n255\n";
    output.write(
        reinterpret_cast<const char*>(gpuOutput.data()),
        static_cast<std::streamsize>(gpuOutput.size())
    );

    if (!output) {
        printf("Could not save output image: %s\n", outputPath);
        cudaFree(deviceInput);
        cudaFree(deviceOutput);
        return 1;
    }

    printf("Input image: %s\n", inputPath);
    printf("Image size: %d x %d\n", width, height);
    printf("CPU blur time: %.3f ms\n", cpuMs);
    printf("GPU total time including transfers: %.3f ms\n", gpuTotalMs);
    printf("Pixel mismatches: %d\n", mismatches);
    printf("Saved blurred image: %s\n", outputPath);

    cudaFree(deviceInput);
    cudaFree(deviceOutput);

    return mismatches == 0 ? 0 : 2;
}