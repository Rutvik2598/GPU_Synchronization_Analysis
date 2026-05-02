// Aggregates the per-variant tables (each defined in its own .cu under
// variants/) into one global registry the bench driver iterates over.
// Add a new variant by: dropping a file in variants/, adding the extern
// declarations here, and appending an entry to kAll[].

#include "variants.cuh"

extern const VariantConfig kEntries_correct[];
extern const int           kCount_correct;
extern const VariantConfig kEntries_no_sync[];
extern const int           kCount_no_sync;
extern const VariantConfig kEntries_sync_load_only[];
extern const int           kCount_sync_load_only;
extern const VariantConfig kEntries_sync_compute_only[];
extern const int           kCount_sync_compute_only;
extern const VariantConfig kEntries_over_sync_inner[];
extern const int           kCount_over_sync_inner;
extern const VariantConfig kEntries_over_sync_per_store[];
extern const int           kCount_over_sync_per_store;
extern const VariantConfig kEntries_warp_sync[];
extern const int           kCount_warp_sync;
extern const VariantConfig kEntries_fence_only[];
extern const int           kCount_fence_only;

namespace {
struct VariantTable {
    const VariantConfig* p;
    int n;
};

const VariantTable kAll[] = {
    { kEntries_correct,             kCount_correct             },
    { kEntries_no_sync,             kCount_no_sync             },
    { kEntries_sync_load_only,      kCount_sync_load_only      },
    { kEntries_sync_compute_only,   kCount_sync_compute_only   },
    { kEntries_over_sync_inner,     kCount_over_sync_inner     },
    { kEntries_over_sync_per_store, kCount_over_sync_per_store },
    { kEntries_warp_sync,           kCount_warp_sync           },
    { kEntries_fence_only,          kCount_fence_only          },
};
constexpr int kNumTables = sizeof(kAll) / sizeof(kAll[0]);
}  // namespace

int num_variant_configs() {
    int s = 0;
    for (int i = 0; i < kNumTables; ++i) s += kAll[i].n;
    return s;
}

const VariantConfig& get_variant_config(int i) {
    for (int t = 0; t < kNumTables; ++t) {
        if (i < kAll[t].n) return kAll[t].p[i];
        i -= kAll[t].n;
    }
    // Shouldn't happen if the caller respects num_variant_configs().
    return kAll[0].p[0];
}
