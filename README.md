# Synchronization in a tiled GEMM: where it belongs, what breaks without it, what it costs

This project takes one well-tuned tiled matrix-multiplication kernel and writes
eight versions of it that differ only in their synchronization. We then sweep
all of them across ten tuning configurations and three matrix sizes, verify
each result against a reference, and report timing side-by-side. The goal is
to make four claims concrete with numbers:

1. There are exactly two points in this kernel where a barrier is required.
2. Removing either barrier corrupts the output, sometimes silently.
3. Adding extra (unnecessary) barriers is correct but slows the kernel down.
4. Choosing the wrong primitive (e.g. `__syncwarp`, `__threadfence_block`)
   is not the same as a block-wide barrier and will produce wrong answers.

## The kernel

The base kernel is the standard tiled GEMM: each block computes a
`(BDY*TY) x (BDX*TX)` block of C, cooperatively loads tiles of A and B into
shared memory, and accumulates partial sums in registers across the K
dimension. The inner loop has the structure:

```
for k_tile in 0..K step TK:
    cooperative load of A tile into As[]
    cooperative load of B tile into Bs[]

    *** SYNC POINT 1: post-load ***

    for kk in 0..TK:
        read As/Bs into per-thread registers
        accumulate acc += a_reg * b_reg

    *** SYNC POINT 2: post-compute ***

write acc back to C
```

**Sync point 1 (post-load)** is required because the threads writing a given
shared-memory entry are different from the threads reading it. Without a
barrier, a consumer can read before the producer has stored.

**Sync point 2 (post-compute)** is required because the next iteration of
`k_tile` writes back into the same `As[]`/`Bs[]` arrays. Without a barrier,
a fast thread loops back and starts overwriting the tile while slower
threads are still reading it.

Both sync points must be `__syncthreads()`, the block-wide barrier.

## The eight variants

Each variant is a self-contained file in `variants/`. The kernel body is
identical across files; only the sync calls differ.

| File                          | What it changes                                | Expected   |
|-------------------------------|-----------------------------------------------|------------|
| `correct.cu`                  | `__syncthreads()` at both required points      | Correct    |
| `no_sync.cu`                  | Both barriers removed                          | Wrong      |
| `sync_load_only.cu`           | Keeps post-load, drops post-compute            | Wrong      |
| `sync_compute_only.cu`        | Drops post-load, keeps post-compute            | Wrong      |
| `over_sync_inner.cu`          | Adds an extra `__syncthreads()` inside `kk`    | Correct    |
| `over_sync_per_store.cu`      | Adds `__syncthreads()` after every shared store| Correct \* |
| `warp_sync.cu`                | Uses `__syncwarp()` instead of `__syncthreads`  | Undefined  |
| `fence_only.cu`               | Uses `__threadfence_block()` instead           | Wrong      |

\* `over_sync_per_store` is *labelled* Correct but is actually undefined for
any config where the cooperative load tile is smaller than the block.
The barrier sits inside `for (i = tid; i < A_TILE; i += NTHREADS)`, so when
`A_TILE < NTHREADS`, threads with `tid >= A_TILE` skip the loop entirely and
never reach the barrier. Divergent `__syncthreads()` is undefined behavior.
We keep the Correct label so the driver flags the surprise.

## The ten tuning configurations

Listed in `configs.def`. They span:

- 64 to 1024 threads per block,
- 32x32 to 128x128 block tiles of C,
- 8 vs 16 K-tile depth,
- skinny (32x128, 128x32) vs square (64x64, 128x128) block tiles.

Every variant is run against every configuration so that the synchronization
cost is measured across regimes (load-bound, compute-bound, register-bound).

## Build and run

```
make
./build/bench               # runs sizes 1024, 2048, 4096
./build/bench 512 1024      # custom sizes
```

This produces:

- A top-N table per matrix size of the fastest correct (variant, config) pairs.
- A per-variant summary row: how many configs verified, mean slowdown vs.
  `correct` at the same config, worst observed relative error on wrong runs.
- `sync_<N>.csv` per matrix size with every (variant, config) row, including
  status, max abs / rel error, time, and GFLOP/s.

## Findings (single-GPU run, RTX 5080, sm_120)

### Correctness

| Variant             | OK at 1024 | OK at 2048 | OK at 4096 |
|---------------------|-----------:|-----------:|-----------:|
| correct             | 10/10      | 10/10      | 10/10      |
| no_sync             | 0/10       | 0/10       | 0/10       |
| sync_load_only      | 6/10       | 2/10       | 3/10       |
| sync_compute_only   | 4/10       | 2/10       | 0/10       |
| over_sync_inner     | 10/10      | 10/10      | 10/10      |
| over_sync_per_store | 9/10       | 9/10       | 9/10       |
| warp_sync           | 0/10       | 0/10       | 0/10       |
| fence_only          | 0/10       | 0/10       | 0/10       |

The wrong variants do not just have small numerical noise. Worst observed
relative error on the wrong runs of `no_sync` was on the order of `1e7`,
i.e. the output is unrelated to A*B.

The "1 wrong out of 10" for `over_sync_per_store` is always the same config:
`BDX32_BDY32_TX2_TY2_TK8` (1024 threads, A-tile of 512 elements). That is
exactly the divergent-`__syncthreads` UB described above.

`sync_load_only` and `sync_compute_only` show that races are
non-deterministic from a verification standpoint: the same kernel can pass
verification on some configs, at some sizes, and fail on others. That is the
worst kind of correctness bug, which is why both barriers belong in the
kernel even when one of them "seems to work."

### Performance (mean slowdown vs. correct at the same config)

| Variant             | N=1024 | N=2048 | N=4096 |
|---------------------|-------:|-------:|-------:|
| correct             | 1.00x  | 1.00x  | 1.00x  |
| no_sync             | 0.89x  | 0.90x  | 0.86x  |
| sync_load_only      | 0.99x  | 0.99x  | 0.99x  |
| sync_compute_only   | 0.95x  | 0.95x  | 0.96x  |
| over_sync_inner     | 1.24x  | 1.27x  | 1.20x  |
| over_sync_per_store | 1.05x  | 1.04x  | 1.05x  |
| warp_sync           | 0.89x  | 0.90x  | 0.87x  |
| fence_only          | 0.91x  | 0.92x  | 0.88x  |

Two things are visible in this table:

1. The wrong variants are reliably *faster* than the correct one (about
   10-15%). Synchronization is not free, and skipping it is exactly the
   tradeoff "you can be fast or correct, pick one."
2. An unnecessary barrier in the inner loop costs about 20-25% throughput,
   even though each individual `__syncthreads()` is cheap. Per-store
   barriers cost about 5% on average and break for some configs entirely.

## File layout

```
common.cuh                 CUDA error-check macro
naive_kernel.cu/.cuh       Reference one-thread-per-output GEMM
variants.cuh               VariantConfig struct + table-entry macro
configs.def                X-macro list of the 10 tuning configs
variants/correct.cu        \
variants/no_sync.cu         \
variants/sync_load_only.cu   \
variants/sync_compute_only.cu \  Eight self-contained variant kernels.
variants/over_sync_inner.cu   /  Each is a full GEMM with its own sync calls.
variants/over_sync_per_store.cu/
variants/warp_sync.cu        /
variants/fence_only.cu      /
variants_registry.cu       Concatenates per-variant tables into one registry
bench.cu                   Driver: sweep, verify, time, dump CSV
Makefile                   Build (default arch sm_120; override with ARCH=...)
```
