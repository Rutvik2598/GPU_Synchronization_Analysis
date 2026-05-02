// === correct ===
// The reference variant: __syncthreads() exactly at the two points where
// it is needed for correctness.
//
//   Sync #1 (line marked POST-LOAD): producers and consumers of the tile
//   are different threads; the barrier orders all the cooperative shared
//   stores before any thread starts reading the tile.
//   Sync #2 (line marked POST-COMPUTE): without it, a thread that finishes
//   the inner-K compute first will loop back and start overwriting As/Bs
//   for the next k_tile while peers are still reading the current tile.
//
// Every other variant is verified and timed against this one.

#include "../variants.cuh"

template <int BDX_, int BDY_, int TX_, int TY_, int TK_>
__global__ static void gemm(const float* __restrict__ A,
                            const float* __restrict__ B,
                            float* __restrict__ C,
                            int M, int N, int K) {
    constexpr int BLOCK_M = BDY_ * TY_;
    constexpr int BLOCK_N = BDX_ * TX_;

    __shared__ float As[BLOCK_M][TK_];
    __shared__ float Bs[TK_][BLOCK_N];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * BDX_ + tx;
    constexpr int NTHREADS = BDX_ * BDY_;

    int block_row = blockIdx.y * BLOCK_M;
    int block_col = blockIdx.x * BLOCK_N;

    float acc[TY_][TX_];
    #pragma unroll
    for (int i = 0; i < TY_; ++i)
        #pragma unroll
        for (int j = 0; j < TX_; ++j)
            acc[i][j] = 0.0f;

    constexpr int A_TILE = BLOCK_M * TK_;
    constexpr int B_TILE = TK_ * BLOCK_N;

    for (int k_tile = 0; k_tile < K; k_tile += TK_) {
        // Cooperative load of A tile into shared memory.
        for (int i = tid; i < A_TILE; i += NTHREADS) {
            int r = i / TK_;
            int c = i % TK_;
            int gr = block_row + r;
            int gc = k_tile + c;
            As[r][c] = (gr < M && gc < K) ? A[gr * K + gc] : 0.0f;
        }
        // Cooperative load of B tile into shared memory.
        for (int i = tid; i < B_TILE; i += NTHREADS) {
            int r = i / BLOCK_N;
            int c = i % BLOCK_N;
            int gr = k_tile + r;
            int gc = block_col + c;
            Bs[r][c] = (gr < K && gc < N) ? B[gr * N + gc] : 0.0f;
        }

        __syncthreads();   // POST-LOAD: required so all stores are visible.

        for (int kk = 0; kk < TK_; ++kk) {
            float a_reg[TY_];
            float b_reg[TX_];
            #pragma unroll
            for (int i = 0; i < TY_; ++i) a_reg[i] = As[i * BDY_ + ty][kk];
            #pragma unroll
            for (int j = 0; j < TX_; ++j) b_reg[j] = Bs[kk][j * BDX_ + tx];
            #pragma unroll
            for (int i = 0; i < TY_; ++i)
                #pragma unroll
                for (int j = 0; j < TX_; ++j)
                    acc[i][j] += a_reg[i] * b_reg[j];
        }

        __syncthreads();   // POST-COMPUTE: required before next iter writes.
    }

    #pragma unroll
    for (int i = 0; i < TY_; ++i) {
        int gr = block_row + i * BDY_ + ty;
        if (gr >= M) continue;
        #pragma unroll
        for (int j = 0; j < TX_; ++j) {
            int gc = block_col + j * BDX_ + tx;
            if (gc < N) C[gr * N + gc] = acc[i][j];
        }
    }
}

template <int Bx, int By, int Tx, int Ty, int Tk>
static void launch(const float* A, const float* B, float* C,
                   int M, int N, int K) {
    constexpr int BLOCK_M = By * Ty;
    constexpr int BLOCK_N = Bx * Tx;
    dim3 block(Bx, By);
    dim3 grid((N + BLOCK_N - 1) / BLOCK_N, (M + BLOCK_M - 1) / BLOCK_M);
    gemm<Bx, By, Tx, Ty, Tk><<<grid, block>>>(A, B, C, M, N, K);
}

#define CFG(BX, BY, TX, TY, TK) \
    VARIANT_TABLE_ENTRY("correct", ExpectedCorrectness::Correct, BX, BY, TX, TY, TK),

extern const VariantConfig kEntries_correct[] = {
#include "../configs.def"
};
extern const int kCount_correct = sizeof(kEntries_correct) / sizeof(kEntries_correct[0]);
#undef CFG
