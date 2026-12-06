#include <stdio.h>
#include "cuda_utils.cuh"

__global__ void wricheek() {
    printf("Hello from GPU thread %d\n", threadIdx.x);
}

int main() {
    wricheek<<<1, 32>>>();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
}
