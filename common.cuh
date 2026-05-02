#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(x) do {                                                   \
    cudaError_t _e = (x);                                                    \
    if (_e != cudaSuccess) {                                                 \
        std::fprintf(stderr, "CUDA error %s at %s:%d\n",                     \
                     cudaGetErrorString(_e), __FILE__, __LINE__);            \
        std::exit(1);                                                        \
    }                                                                        \
} while (0)
