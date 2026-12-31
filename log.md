| kernel | version | predicted | time_ms | bw_or_gflops | change |
| :--- | :--- | :--- | :--- | :--- | :--- |
| vector_add_sweep | 0.768 ms (t=256) | 262.2 GB/s (~82% peak) | 5 warmup, 25 runs median; t=32 dropped to 151.4 GB/s (1.330 ms); t=64..1024 within ~1.3% |
| matrix_copy | 4096x4096 fp32 (32,8) | 250 GB/s (~0.537 ms) | 0.581632 | 230.761 GB/s | best shape; max_err=0; CPU 47.7527 ms (2.81068 GB/s, cold first-touch) |
| matrix_copy | 4096x4096 fp32 (16,16) | — | 0.58864 | 228.013 GB/s | max_err=0; -1.2% vs (32,8) |
| matrix_copy | 4096x4096 fp32 (8,32) | — | 0.629568 | 213.19 GB/s | max_err=0; -7.6% vs (32,8), spread 0.624-0.651 ms |
