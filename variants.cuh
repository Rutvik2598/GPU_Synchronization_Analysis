#pragma once

// One row per (variant x tuning config) combination. The bench driver iterates
// over these, runs each, verifies vs the naive reference, and reports timing
// and correctness side-by-side.

enum class ExpectedCorrectness {
    Correct,        // must verify - barrier placement is sound
    Wrong,          // expected to race and produce wrong numbers
    Undefined,      // legal-on-paper but on-device behavior is policy-dependent
                    //   (e.g. warp_sync may "happen to work" for tiny blocks)
};

struct VariantConfig {
    const char* variant;     // "correct", "no_sync", ...
    const char* config;      // "BDX32_BDY8_TX4_TY4_TK8"
    int bdx, bdy, tx, ty, tk;
    int block_m;
    int block_n;
    int threads;
    int smem_bytes;
    ExpectedCorrectness expected;
    void (*launch)(const float*, const float*, float*, int, int, int);
};

int num_variant_configs();
const VariantConfig& get_variant_config(int i);

// Pure boilerplate: each standalone variant uses this to fill its registry
// table by expanding configs.def. Pointer field references the variant's
// own `launch<BX,BY,TX,TY,TK>` template specialization (no shared kernel
// indirection - the kernel body lives inside each variant.cu).
#define VARIANT_TABLE_ENTRY(NAME, EXPECTED, BX, BY, TX, TY, TK)               \
    { NAME,                                                                   \
      "BDX" #BX "_BDY" #BY "_TX" #TX "_TY" #TY "_TK" #TK,                     \
      BX, BY, TX, TY, TK,                                                     \
      (BY) * (TY), (BX) * (TX), (BX) * (BY),                                  \
      (int)(((BY) * (TY) * (TK) + (TK) * (BX) * (TX)) * sizeof(float)),       \
      EXPECTED,                                                               \
      &launch<BX, BY, TX, TY, TK> }
