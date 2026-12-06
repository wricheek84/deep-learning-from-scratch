#include <stdio.h>
#include <cuda_runtime.h>

int main() {
    int dc = 0;
    cudaError_t error = cudaGetDeviceCount(&dc);
    if (error != cudaSuccess) {
        fprintf(stderr, "Failed to get device count: %s\n", cudaGetErrorString(error));
        return -1;
    }
    if (dc == 0) {
        printf("No CUDA devices found.\n");
        return 0;
    }
    printf("Number of CUDA devices: %d\n", dc);
    for (int i = 0; i < dc; i++) {
        cudaDeviceProp dp;
        cudaGetDeviceProperties(&dp, i);
        int memClockKHz = 0;
        cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, i);
        double peakBandwidth = 2.0 * (memClockKHz * 1000.0) * (dp.memoryBusWidth / 8.0) / 1e9;

        printf("Device %d: %s\n", i, dp.name);
        printf("compute capability: %d.%d\n", dp.major, dp.minor);
        printf("Total global memory: %.2f GB\n", dp.totalGlobalMem / (1024.0f * 1024.0f * 1024.0f));
        printf("number of sms: %d\n", dp.multiProcessorCount);
        printf("warp size: %d\n", dp.warpSize);
        printf("maximum threads per block: %d\n", dp.maxThreadsPerBlock);
        printf("max threads per sm: %d\n", dp.maxThreadsPerMultiProcessor);
        printf("registers per block: %d\n", dp.regsPerBlock);
        printf("shared memory per block: %zu bytes\n", dp.sharedMemPerBlock);
        printf("maximum grid size: %d x %d x %d\n", dp.maxGridSize[0], dp.maxGridSize[1], dp.maxGridSize[2]);
        printf("maximum block size: %d x %d x %d\n", dp.maxThreadsDim[0], dp.maxThreadsDim[1], dp.maxThreadsDim[2]);
        printf("Peak memory bandwidth: %.2f GB/s\n", peakBandwidth);
    }
    return 0;
}
