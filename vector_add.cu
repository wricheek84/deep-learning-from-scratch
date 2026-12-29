#include <iostream>
#include <cuda_runtime.h>
#include "cuda_utils.cuh"
#include <vector>
#include <algorithm>

using namespace std;

__global__ void va(const float *a, const float *b, float *c, int n){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx < n){
        c[idx] = a[idx] + b[idx];
    }
}

int main(){
    int n = 1 << 24;
    size_t size = (size_t)n * sizeof(float);

    float *a, *b, *c, *ref;

    a = (float*)malloc(size);
    b = (float*)malloc(size);
    c = (float*)malloc(size);
    ref = (float*)malloc(size);

    fill_random(a, n);
    fill_random(b, n);

    for(int i = 0; i < n; i++){
        ref[i] = a[i] + b[i];
    }

    float *x, *y, *z;

    CUDA_CHECK(cudaMalloc((void**)&x, size));
    CUDA_CHECK(cudaMalloc((void**)&y, size));
    CUDA_CHECK(cudaMalloc((void**)&z, size));

    CUDA_CHECK(cudaMemcpy(x, a, size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(y, b, size, cudaMemcpyHostToDevice));

    int block_sizes[] = {32, 64, 128, 256, 512, 1024};

    GpuTimer timer;
    timer.init();

    for(int threads : block_sizes){
        int blocks = (n + threads - 1) / threads;

        CUDA_CHECK(cudaMemset(z, 0, size));

        for(int i = 0; i < 5; i++){
            va<<<blocks, threads>>>(x, y, z, n);
            CUDA_CHECK(cudaGetLastError());
        }

        CUDA_CHECK(cudaDeviceSynchronize());

        vector<float> times;

        for(int i = 0; i < 25; i++){
            timer.begin();

            va<<<blocks, threads>>>(x, y, z, n);
            CUDA_CHECK(cudaGetLastError());

            float ms = timer.end();
            times.push_back(ms);
        }

        sort(times.begin(), times.end());

        float median_ms = times[times.size() / 2];
        float min_ms = times.front();
        float max_ms = times.back();

        CUDA_CHECK(cudaMemcpy(c, z, size, cudaMemcpyDeviceToHost));

        float err = max_abs_diff(c, ref, n);
        double gbps = (3.0 * (double)size) / ((double)median_ms * 1e6);

        cout << "threads=" << threads
             << " blocks=" << blocks
             << " max_err=" << err
             << " median_ms=" << median_ms
             << " min_ms=" << min_ms
             << " max_ms=" << max_ms
             << " bw_gbs=" << gbps << endl;
    }

    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(y));
    CUDA_CHECK(cudaFree(z));

    free(a);
    free(b);
    free(c);
    free(ref);

    return 0;
}
