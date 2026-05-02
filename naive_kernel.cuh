#pragma once

// Reference GEMM (one thread per output element, no shared memory, no sync).
// Used as the source-of-truth output that every variant is verified against.
void launch_naive(const float* A, const float* B, float* C,
                  int M, int N, int K);
