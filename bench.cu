// Sweep driver for the synchronization study. For each (variant x config x
// matrix size) we:
//   1. Launch the variant kernel into a fresh output buffer.
//   2. Compare its output against the naive reference (which uses no
//      shared memory and no synchronization, and is verified independently).
//   3. Classify the result as OK / SILENT-WRONG / LAUNCH-FAIL.
//   4. Time it (warmup + repeated runs) and compute GFLOP/s.
//
// Outputs:
//   - Per-size top-N table of fastest correct variants.
//   - Per-variant summary (correctness rate, mean slowdown vs correct
//     baseline at the same config).
//   - Per-(variant,config) CSV dumped to sync_<N>.csv for offline plotting.

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <map>
#include <string>

#include "common.cuh"
#include "naive_kernel.cuh"
#include "variants.cuh"

template <typename Fn>
static float time_ms(Fn&& fn, int warmup, int iters) {
    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s));
    CUDA_CHECK(cudaEventCreate(&e));
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(s));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
    CUDA_CHECK(cudaEventDestroy(s));
    CUDA_CHECK(cudaEventDestroy(e));
    return ms / iters;
}

static double gflops(int M, int N, int K, float ms) {
    double ops = 2.0 * (double)M * (double)N * (double)K;
    return ops / (ms * 1.0e-3) / 1.0e9;
}

enum class VerifyStatus { OK, SilentWrong, LaunchFail };

static VerifyStatus verify(const std::vector<float>& got,
                           const std::vector<float>& ref,
                           int /*K*/,
                           double& max_abs, double& max_rel) {
    // Per-element threshold: atol + rtol*|ref|. atol covers near-zero
    // reference values where a relative test is meaningless; rtol covers the
    // legitimate fp32 reordering noise (any sane sum order should match
    // within ~1e-3 relative for our value distribution). A real race
    // typically blows past both by orders of magnitude.
    constexpr double atol = 1e-4;
    constexpr double rtol = 1e-3;
    max_abs = 0.0;
    max_rel = 0.0;
    bool any_fail = false;
    for (size_t i = 0; i < got.size(); ++i) {
        double g = (double)got[i];
        if (std::isnan(g) || std::isinf(g)) {
            max_abs = INFINITY;
            max_rel = INFINITY;
            return VerifyStatus::SilentWrong;
        }
        double r_ = (double)ref[i];
        double d  = std::fabs(g - r_);
        double rel = d / (std::fabs(r_) + 1e-12);
        if (d   > max_abs) max_abs = d;
        if (rel > max_rel) max_rel = rel;
        if (d > atol + rtol * std::fabs(r_)) any_fail = true;
    }
    return any_fail ? VerifyStatus::SilentWrong : VerifyStatus::OK;
}

struct Result {
    int           idx;
    VerifyStatus  status;
    double        max_abs, max_rel;
    float         t_ms;
    double        gflops;
};

static const char* status_str(VerifyStatus s) {
    switch (s) {
        case VerifyStatus::OK:          return "OK";
        case VerifyStatus::SilentWrong: return "WRONG";
        case VerifyStatus::LaunchFail:  return "LAUNCH";
    }
    return "?";
}

static const char* expected_str(ExpectedCorrectness e) {
    switch (e) {
        case ExpectedCorrectness::Correct:   return "Correct";
        case ExpectedCorrectness::Wrong:     return "Wrong";
        case ExpectedCorrectness::Undefined: return "Undef";
    }
    return "?";
}

// Single sweep at one matrix size. Returns one Result per registered
// (variant, config) pair, in registry order.
static std::vector<Result> run_size(int N) {
    int M = N, K = N;
    size_t bytes = (size_t)M * N * sizeof(float);

    std::vector<float> hA((size_t)M * K), hB((size_t)K * N);
    for (auto& v : hA) v = (float)((std::rand() % 201 - 100) / 1000.0);
    for (auto& v : hB) v = (float)((std::rand() % 201 - 100) / 1000.0);

    float *dA, *dB, *dC_ref, *dC_var;
    CUDA_CHECK(cudaMalloc(&dA,    (size_t)M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB,    (size_t)K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC_ref, bytes));
    CUDA_CHECK(cudaMalloc(&dC_var, bytes));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float),
                          cudaMemcpyHostToDevice));

    launch_naive(dA, dB, dC_ref, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hRef(bytes / sizeof(float));
    CUDA_CHECK(cudaMemcpy(hRef.data(), dC_ref, bytes, cudaMemcpyDeviceToHost));

    int n_var = num_variant_configs();
    std::vector<Result> out(n_var);
    std::vector<float> hVar(hRef.size());

    int iters  = (N <= 1024) ? 10 : (N <= 2048) ? 5 : 3;
    int warmup = 1;

    for (int i = 0; i < n_var; ++i) {
        const auto& vc = get_variant_config(i);
        Result& r = out[i];
        r.idx = i;

        // Reset output buffer to a sentinel so leftover values from a prior
        // run can't make a racy variant look "correct" by coincidence.
        CUDA_CHECK(cudaMemset(dC_var, 0xFF, bytes));

        vc.launch(dA, dB, dC_var, M, N, K);
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            r.status  = VerifyStatus::LaunchFail;
            r.max_abs = r.max_rel = NAN;
            r.t_ms    = NAN;
            r.gflops  = 0.0;
            (void)cudaGetLastError();
            continue;
        }
        CUDA_CHECK(cudaMemcpy(hVar.data(), dC_var, bytes,
                              cudaMemcpyDeviceToHost));
        r.status = verify(hVar, hRef, K, r.max_abs, r.max_rel);

        r.t_ms   = time_ms([&]{ vc.launch(dA, dB, dC_var, M, N, K); },
                           warmup, iters);
        r.gflops = gflops(M, N, K, r.t_ms);
    }

    cudaFree(dA); cudaFree(dB); cudaFree(dC_ref); cudaFree(dC_var);
    return out;
}

// Top-N fastest *correct* variants at this size.
static void print_topN_correct(const std::vector<Result>& res, int N, int top) {
    std::vector<int> order(res.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = (int)i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        bool oka = res[a].status == VerifyStatus::OK;
        bool okb = res[b].status == VerifyStatus::OK;
        if (oka != okb) return oka;
        return res[a].gflops > res[b].gflops;
    });

    std::printf("\n=== Top %d correct (variant,config) at M=N=K=%d ===\n", top, N);
    std::printf("+----+----------------------+--------------------------+-----+----------+------------+------------+\n");
    std::printf("| #  | Variant              | Config                   | TPB | Block    | Time (ms)  |  GFLOP/s   |\n");
    std::printf("+----+----------------------+--------------------------+-----+----------+------------+------------+\n");
    int rank = 0;
    for (int i : order) {
        const auto& r = res[i];
        const auto& vc = get_variant_config(i);
        if (r.status != VerifyStatus::OK) break;
        if (++rank > top) break;
        char tile[16];
        std::snprintf(tile, sizeof(tile), "%dx%d", vc.block_m, vc.block_n);
        std::printf("| %2d | %-20s | %-24s | %3d | %-8s | %10.3f | %10.1f |\n",
                    rank, vc.variant, vc.config, vc.threads, tile,
                    r.t_ms, r.gflops);
    }
    std::printf("+----+----------------------+--------------------------+-----+----------+------------+------------+\n");
}

// One row per variant: how many configs verified, how many didn't, mean
// runtime overhead vs the matched 'correct' run at the same config.
static void print_variant_summary(const std::vector<Result>& res, int N) {
    // Map config-name -> (correct variant time, configs we've seen the
    // baseline for) so we can compute slowdowns within the same config.
    std::map<std::string, float> baseline_ms;
    for (size_t i = 0; i < res.size(); ++i) {
        const auto& vc = get_variant_config((int)i);
        if (std::strcmp(vc.variant, "correct") != 0) continue;
        if (res[i].status != VerifyStatus::OK) continue;
        baseline_ms[vc.config] = res[i].t_ms;
    }

    struct Agg {
        int n_total = 0, n_ok = 0, n_wrong = 0, n_fail = 0;
        double sum_slowdown = 0.0;   // (variant_ms / correct_ms) summed
        int    n_slowdown = 0;
        double worst_max_rel = 0.0;  // for wrong runs only
    };
    std::map<std::string, Agg> per_variant;
    std::vector<std::string> variant_order;   // preserve registry order

    for (size_t i = 0; i < res.size(); ++i) {
        const auto& vc = get_variant_config((int)i);
        const auto& r  = res[i];
        auto it = per_variant.find(vc.variant);
        if (it == per_variant.end()) {
            variant_order.emplace_back(vc.variant);
            it = per_variant.emplace(vc.variant, Agg{}).first;
        }
        Agg& a = it->second;
        ++a.n_total;
        switch (r.status) {
            case VerifyStatus::OK:          ++a.n_ok;    break;
            case VerifyStatus::SilentWrong: ++a.n_wrong;
                if (std::isfinite(r.max_rel) && r.max_rel > a.worst_max_rel)
                    a.worst_max_rel = r.max_rel;
                break;
            case VerifyStatus::LaunchFail:  ++a.n_fail;  break;
        }
        if (r.status != VerifyStatus::LaunchFail) {
            auto bit = baseline_ms.find(vc.config);
            if (bit != baseline_ms.end() && bit->second > 0.0f) {
                a.sum_slowdown += (double)r.t_ms / (double)bit->second;
                ++a.n_slowdown;
            }
        }
    }

    std::printf("\n=== Per-variant summary at M=N=K=%d ===\n", N);
    std::printf("+----------------------+----------+------+-------+--------+------------------+----------------+\n");
    std::printf("| Variant              | Expected | OK   | Wrong | Launch | Mean slowdown vs | Worst rel err  |\n");
    std::printf("|                      |          |      |       |  fail  |   correct (x)    |   on wrong run |\n");
    std::printf("+----------------------+----------+------+-------+--------+------------------+----------------+\n");
    for (const auto& name : variant_order) {
        const auto& a = per_variant[name];
        // Look up expected for this variant (any config has it).
        ExpectedCorrectness exp = ExpectedCorrectness::Correct;
        for (int i = 0; i < num_variant_configs(); ++i) {
            const auto& vc = get_variant_config(i);
            if (name == vc.variant) { exp = vc.expected; break; }
        }
        double mean_sd = (a.n_slowdown > 0) ? a.sum_slowdown / a.n_slowdown : NAN;
        if (std::isfinite(mean_sd)) {
            std::printf("| %-20s | %-8s | %4d | %5d | %6d | %15.3fx | %14.2e |\n",
                        name.c_str(), expected_str(exp),
                        a.n_ok, a.n_wrong, a.n_fail, mean_sd,
                        a.worst_max_rel);
        } else {
            std::printf("| %-20s | %-8s | %4d | %5d | %6d | %16s | %14.2e |\n",
                        name.c_str(), expected_str(exp),
                        a.n_ok, a.n_wrong, a.n_fail, "n/a",
                        a.worst_max_rel);
        }
    }
    std::printf("+----------------------+----------+------+-------+--------+------------------+----------------+\n");

    // Cross-check: anything that disagrees with its 'expected' label is
    // either a buggy variant or an interesting "this happens to work"
    // observation worth calling out in the writeup.
    bool any_surprise = false;
    for (const auto& name : variant_order) {
        ExpectedCorrectness exp = ExpectedCorrectness::Correct;
        for (int i = 0; i < num_variant_configs(); ++i) {
            const auto& vc = get_variant_config(i);
            if (name == vc.variant) { exp = vc.expected; break; }
        }
        const auto& a = per_variant[name];
        if (exp == ExpectedCorrectness::Correct && (a.n_wrong || a.n_fail)) {
            std::printf("  [!] '%s' was expected correct but had %d wrong / %d launch-fail\n",
                        name.c_str(), a.n_wrong, a.n_fail);
            any_surprise = true;
        }
        if (exp == ExpectedCorrectness::Wrong && a.n_ok > 0) {
            std::printf("  [!] '%s' was expected wrong but %d/%d configs verified - likely lucky timing\n",
                        name.c_str(), a.n_ok, a.n_total);
            any_surprise = true;
        }
    }
    if (!any_surprise) std::printf("  (all variants matched their expected-correctness labels)\n");
}

static void dump_csv(const std::vector<Result>& res, int N) {
    char path[64];
    std::snprintf(path, sizeof(path), "sync_%d.csv", N);
    FILE* f = std::fopen(path, "w");
    if (!f) { std::perror(path); return; }
    std::fprintf(f,
        "variant,config,bdx,bdy,tx,ty,tk,block_m,block_n,threads,smem_bytes,"
        "expected,status,max_abs,max_rel,time_ms,gflops\n");
    for (const auto& r : res) {
        const auto& vc = get_variant_config(r.idx);
        std::fprintf(f,
            "%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%s,%s,%g,%g,%g,%g\n",
            vc.variant, vc.config,
            vc.bdx, vc.bdy, vc.tx, vc.ty, vc.tk,
            vc.block_m, vc.block_n, vc.threads, vc.smem_bytes,
            expected_str(vc.expected),
            status_str(r.status),
            r.max_abs, r.max_rel,
            (r.status == VerifyStatus::LaunchFail) ? 0.0 : (double)r.t_ms,
            (r.status == VerifyStatus::LaunchFail) ? 0.0 : r.gflops);
    }
    std::fclose(f);
    std::printf("Wrote %s (%d rows)\n", path, (int)res.size());
}

int main(int argc, char** argv) {
    std::srand(0xC0FFEE);

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s  (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    std::printf("Sweeping %d (variant, config) combinations.\n",
                num_variant_configs());

    std::vector<int> sizes = {1024, 2048, 4096};
    if (argc > 1) {
        sizes.clear();
        for (int i = 1; i < argc; ++i) sizes.push_back(std::atoi(argv[i]));
    }

    for (int n : sizes) {
        std::printf("\n========== M=N=K=%d ==========\n", n);
        auto res = run_size(n);
        print_topN_correct(res, n, 10);
        print_variant_summary(res, n);
        dump_csv(res, n);
    }
    return 0;
}
