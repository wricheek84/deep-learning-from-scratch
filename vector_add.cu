#include<iostream>
#include<cuda_runtime.h>
using namespace std;

__global__ void va(int *a, int *b, int *c, int n){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx < n){
        c[idx] = a[idx] + b[idx];
    }
}

int main(){
    int n = 1000;
    int size = n * sizeof(int);

    int *a, *b, *c;

    a = (int*)malloc(size);
    b = (int*)malloc(size);
    c = (int*)malloc(size);

    for(int i = 0; i < n; i++){
        a[i] = i;
        b[i] = 3 * i;
    }

    int *x, *y, *z;

    cudaMalloc((void**)&x, size);
    cudaMalloc((void**)&y, size);
    cudaMalloc((void**)&z, size);

    cudaMemcpy(x, a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(y, b, size, cudaMemcpyHostToDevice);

    int threads = 1024;
    int blocks = (n + threads - 1) / threads;

    va<<<blocks, threads>>>(x, y, z, n);

    cudaDeviceSynchronize();

    cudaMemcpy(c, z, size, cudaMemcpyDeviceToHost);

    for(int i = 0; i < n; i++){
        cout << c[i] << " ";
    }

    cudaFree(x);
    cudaFree(y);
    cudaFree(z);

    free(a);
    free(b);
    free(c);

    return 0;
}
