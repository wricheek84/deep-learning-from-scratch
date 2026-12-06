#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(1); \
        } \
    } while (0)

struct GpuTimer {
    cudaEvent_t start;
    cudaEvent_t stop;

    void init() {
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
    }

    void begin() {
        CUDA_CHECK(cudaEventRecord(start, 0));
    }

    float end() {
        CUDA_CHECK(cudaEventRecord(stop, 0));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

        return ms;
    }
};

void fill_random(float *arr, int n) {
    for (int i = 0; i < n; i++) {
        arr[i] = (float)rand() / RAND_MAX;
    }
}

float max_abs_diff(const float *a, const float *b, int n) {
    float max_err = 0.0f;

    for (int i = 0; i < n; i++) {
        float diff = fabsf(a[i] - b[i]);

        if (diff > max_err) {
            max_err = diff;
        }
    }

    return max_err;
}
