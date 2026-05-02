// === sync_load_only ===
// Keep the post-load barrier; drop the post-compute one. Looks safe at a
// glance because the post-load barrier on the *next* iteration "should"
// fix everything - but there is no barrier between this iteration's
// compute reads of As/Bs and the next iteration's stores into the same
// arrays. A warp that finishes its register-tile compute quickly will
// issue the next k_tile's shared stores while peers are still reading
// the previous tile.
//
// Expectation: wrong, but often subtly. Some configs may "look" right
// because the inner-K loop is long enough to mask the race.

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
        for (int i = tid; i < A_TILE; i += NTHREADS) {
            int r = i / TK_;
            int c = i % TK_;
            int gr = block_row + r;
            int gc = k_tile + c;
            As[r][c] = (gr < M && gc < K) ? A[gr * K + gc] : 0.0f;
        }
        for (int i = tid; i < B_TILE; i += NTHREADS) {
            int r = i / BLOCK_N;
            int c = i % BLOCK_N;
            int gr = k_tile + r;
            int gc = block_col + c;
            Bs[r][c] = (gr < K && gc < N) ? B[gr * N + gc] : 0.0f;
        }

        __syncthreads();   // POST-LOAD: kept.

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

        // *** No POST-COMPUTE barrier - next iter's stores can overlap. ***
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
    VARIANT_TABLE_ENTRY("sync_load_only", ExpectedCorrectness::Wrong, BX, BY, TX, TY, TK),

extern const VariantConfig kEntries_sync_load_only[] = {
#include "../configs.def"
};
extern const int kCount_sync_load_only = sizeof(kEntries_sync_load_only) / sizeof(kEntries_sync_load_only[0]);
#undef CFG
