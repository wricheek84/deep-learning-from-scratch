#include <iostream>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>
#include "cuda_utils.cuh"

using namespace std;

__global__ void matrix_copy(
    const float* in,
    float* out,
    int width,
    int height
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < height && col < width) {
        size_t idx = (size_t)row * width + col;
        out[idx] = in[idx];
    }
}

int main() {
    int width = 4096;
    int height = 4096;

    size_t n = (size_t)width * height;
    size_t size = n * sizeof(float);


    float* h_in = (float*)malloc(size);
    float* h_out = (float*)malloc(size);
    float* h_ref = (float*)malloc(size);

    fill_random(h_in, n);


    auto cpu_start = chrono::steady_clock::now();

    for (size_t i = 0; i < n; i++) {
        h_ref[i] = h_in[i];
    }

    auto cpu_end = chrono::steady_clock::now();

    double cpu_ms = chrono::duration<double, milli>(
        cpu_end - cpu_start
    ).count();

    double cpu_bw = (2.0 * size) / (cpu_ms * 1e6);

    cout << "CPU Copy: "
         << "time = " << cpu_ms << " ms, "
         << "BW = " << cpu_bw << " GB/s\n";

    float* d_in;
    float* d_out;

    CUDA_CHECK(cudaMalloc(&d_in, size));
    CUDA_CHECK(cudaMalloc(&d_out, size));

    CUDA_CHECK(cudaMemcpy(
        d_in, h_in, size, cudaMemcpyHostToDevice
    ));

    GpuTimer timer;
    timer.init();

    vector<dim3> block_shapes = {
        dim3(32, 8),
        dim3(16, 16),
        dim3(8, 32)
    };


    for (dim3 block : block_shapes) {

        dim3 grid(
            (width + block.x - 1) / block.x,
            (height + block.y - 1) / block.y
        );

        CUDA_CHECK(cudaMemset(d_out, 0, size));


        for (int i = 0; i < 5; i++) {
            matrix_copy<<<grid, block>>>(
                d_in, d_out, width, height
            );

            CUDA_CHECK(cudaGetLastError());
        }

        CUDA_CHECK(cudaDeviceSynchronize());


        vector<float> timings;

        for (int i = 0; i < 25; i++) {
            timer.begin();

            matrix_copy<<<grid, block>>>(
                d_in, d_out, width, height
            );

            CUDA_CHECK(cudaGetLastError());

            float ms = timer.end();
            timings.push_back(ms);
        }

        sort(timings.begin(), timings.end());

        float median_ms = timings[timings.size() / 2];
        float min_ms = timings.front();
        float max_ms = timings.back();


        CUDA_CHECK(cudaMemcpy(
            h_out, d_out, size, cudaMemcpyDeviceToHost
        ));

        float max_err = max_abs_diff(h_out, h_ref, n);


        double bw_gbs = (2.0 * size) / (median_ms * 1e6);

        cout << "Block: (" << block.x << ", " << block.y << ") "
             << "Grid: (" << grid.x << ", " << grid.y << ") "
             << "max_err = " << max_err << " "
             << "median_ms = " << median_ms << " "
             << "min_ms = " << min_ms << " "
             << "max_ms = " << max_ms << " "
             << "bw_gbs = " << bw_gbs << "\n";
    }


    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));

    free(h_in);
    free(h_out);
    free(h_ref);

    return 0;
}
