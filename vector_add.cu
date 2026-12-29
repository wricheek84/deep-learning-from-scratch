#include <iostream>
#include <cuda_runtime.h>
#include "cuda_utils.cuh"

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

    int threads = 1024;
    int blocks = (n + threads - 1) / threads;

    va<<<blocks, threads>>>(x, y, z, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    GpuTimer timer;
    timer.init();
    timer.begin();
    va<<<blocks, threads>>>(x, y, z, n);
    CUDA_CHECK(cudaGetLastError());
    float ms = timer.end();

    CUDA_CHECK(cudaMemcpy(c, z, size, cudaMemcpyDeviceToHost));

    float err = max_abs_diff(c, ref, n);
    double gbps = (3.0 * (double)size) / ((double)ms * 1e6);

    cout << "n=" << n << " max_err=" << err << " time_ms=" << ms << " bw_gbs=" << gbps << endl;

    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(y));
    CUDA_CHECK(cudaFree(z));

    free(a);
    free(b);
    free(c);
    free(ref);

    return 0;
}
