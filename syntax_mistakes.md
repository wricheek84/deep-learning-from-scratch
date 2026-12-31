- `cudadeviceprop` -> `cudaDeviceProp` -> C++ names are case-sensitive
- `printf(stderr, ...)` -> `fprintf(stderr, ...)` -> writing to a stream needs `fprintf`
- `/ 1024.f * 1024.f ...` -> `/ (1024.0f * 1024.0f * 1024.0f)` -> `*` and `/` run left to right; match `%zu` to `size_t`
- `__global__void` -> `__global__ void` -> keep a space between qualifier and return type
- `wricheek<<1,32>>>` -> `wricheek<<<1, 32>>>();` -> use three brackets per side plus `()`
| missing <vector> / <algorithm> | used vector and sort without headers | include <vector> and <algorithm> explicitly |
- missing `timer.init();` -> call `timer.init();` after `GpuTimer timer;` -> CUDA events must be created before `begin()`/`end()`
- `timer.ms()` -> `float ms = timer.end();` -> `GpuTimer::end()` returns elapsed ms directly
- `dim3(8, 32);` inside `{ ... }` -> `dim3(8, 32)` -> no semicolon inside initializer lists
