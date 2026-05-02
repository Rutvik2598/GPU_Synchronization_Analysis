CUDA_HOME ?= /usr/local/cuda-12.8
NVCC      ?= $(CUDA_HOME)/bin/nvcc
ARCH      ?= sm_120

BUILD_DIR := build

NVCCFLAGS = -O3 -std=c++17 -arch=$(ARCH) \
            --expt-relaxed-constexpr \
            -Xcompiler -Wno-deprecated-declarations

VARIANT_SRCS = variants/correct.cu \
               variants/no_sync.cu \
               variants/sync_load_only.cu \
               variants/sync_compute_only.cu \
               variants/over_sync_inner.cu \
               variants/over_sync_per_store.cu \
               variants/warp_sync.cu \
               variants/fence_only.cu

VARIANT_OBJS = $(patsubst variants/%.cu,$(BUILD_DIR)/var_%.o,$(VARIANT_SRCS))

OBJS = $(BUILD_DIR)/bench.o \
       $(BUILD_DIR)/naive_kernel.o \
       $(BUILD_DIR)/variants_registry.o \
       $(VARIANT_OBJS)

BIN = $(BUILD_DIR)/bench

all: $(BIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BIN): $(OBJS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $(OBJS) -o $(BIN)

$(BUILD_DIR)/bench.o: bench.cu common.cuh naive_kernel.cuh variants.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c bench.cu -o $@

$(BUILD_DIR)/naive_kernel.o: naive_kernel.cu naive_kernel.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c naive_kernel.cu -o $@

$(BUILD_DIR)/variants_registry.o: variants_registry.cu variants.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c variants_registry.cu -o $@

# Each variant TU is a self-contained kernel + launcher + registry table.
# It expands the configs.def list to instantiate the templated kernel once
# per CFG entry. --threads 0 lets nvcc fan out compilation across cores.
$(BUILD_DIR)/var_%.o: variants/%.cu variants.cuh configs.def | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) --threads 0 -c $< -o $@

run: $(BIN)
	./$(BIN)

clean:
	rm -rf $(BUILD_DIR) sync_*.csv

.PHONY: all run clean
