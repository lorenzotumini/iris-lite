# Iris Lite - C Image Generation Engine
# Supported models: FLUX.2 Klein (4B/9B), Z-Image-Turbo (6B), FLUX.3 Image Klein
# Makefile

CC = gcc
CPU_ARCH_FLAGS ?= -march=native
CFLAGS_BASE = -Wall -Wextra -O3 $(CPU_ARCH_FLAGS) -ffast-math
LDFLAGS = -lm

# Platform detection
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

# Source files
SRCS = iris.c iris_kernels.c iris_cpu_int8.c iris_tokenizer.c iris_vae.c iris_taef2.c iris_transformer_flux.c iris_transformer_zimage.c iris_transformer_flux3.c iris_sample.c iris_image.c iris_upscale.c jpeg.c iris_safetensors.c iris_qwen3.c iris_qwen3_tokenizer.c terminals.c
OBJS = $(SRCS:.c=.o)
CLI_SRCS = iris_cli.c linenoise.c embcache.c
CLI_OBJS = $(CLI_SRCS:.c=.o)
MAIN = main.c
TARGET = iris
LIB = libiris.a

# Debug build flags
DEBUG_CFLAGS = -Wall -Wextra -g -O0 -DDEBUG -fsanitize=address

.PHONY: all clean debug lib install info test pngtest help generic blas blas-portable mps cuda cuda-portable rocm
.NOTPARALLEL: mps

# Default: show available targets
all: help

help:
	@echo "Iris Lite - Build Targets"
	@echo ""
	@echo "Choose a backend:"
	@echo "  make generic  - Pure C, no dependencies (slow)"
	@echo "  make blas     - With BLAS acceleration (~30x faster)"
	@echo "  make blas-portable - BLAS with compiler baseline ISA and runtime INT8 dispatch"
	@echo "  make cuda     - NVIDIA GPU (automatic device, streamed or hybrid execution)"
	@echo "  make cuda-portable - Multi-architecture NVIDIA GPU build (supported consumer SMs)"
	@echo "  make rocm     - AMD GPU (ROCm/HIP)"
ifeq ($(UNAME_S),Darwin)
ifeq ($(UNAME_M),arm64)
	@echo "  make mps      - Apple Silicon with Metal GPU (fastest)"
endif
endif
	@echo ""
	@echo "Other targets:"
	@echo "  make clean    - Remove build artifacts"
	@echo "  make test     - Run inference test"
	@echo "  make test-cpu-int8 - Check CPU INT8 dispatch and grouped projections"
	@echo "  make test-cpu-attention - Check tiled BLAS attention without model weights"
	@echo "  make test-cpu-conv - Check tiled BLAS convolution without model weights"
	@echo "  make test-compact - Check installed Quality and Fast models"
	@echo "  make test-cuda-compact - Compare streamed and resident Quality outputs on CUDA"
	@echo "  make test-cuda-bf16    - Compare BF16 CUDA outputs under different VRAM budgets"
	@echo "  make test-cuda-policy  - Check CUDA placement decisions without a GPU"
	@echo "  make test-cuda-attention - Check long attention on SM 6.1 (no weights needed)"
	@echo "  make test-cuda-layout - Compare BF16 projection layouts on SM 6.1 (no weights needed)"
	@echo "  make test-cuda-workspace - Check INT8 chaining under a tight CUDA limit"
	@echo "  make test-downloads - Test the downloaders offline (no weights needed)"
	@echo "  make test-upscale - Check 2x enlargement (Quality when x2plus is installed)"
	@echo "  make test-predictions - Check FLUX.2 preview math (no weights needed)"
	@echo "  make test-schedules - Check Quality three-step schedules (no weights needed)"
	@echo "  make iris-quantize - Build the FLUX.2 INT8 checkpoint and sidecar packer"
	@echo "  make pngtest  - Compare PNG load on compressed image"
	@echo "  make info     - Show build configuration"
	@echo "  make lib      - Build static library"
	@echo ""
	@echo "Example: make blas && ./download_model.sh quality && ./iris -d iris-lite-quality -p \"a cat\" -o cat.png"

# =============================================================================
# Backend: generic (pure C, no BLAS)
# =============================================================================
generic: CFLAGS = $(CFLAGS_BASE) -DGENERIC_BUILD
generic: clean $(TARGET) $(LIB)
	@echo ""
	@echo "Built with GENERIC backend (pure C, no BLAS)"
	@echo "This will be slow but has zero dependencies."

# =============================================================================
# Backend: blas (Accelerate on macOS, OpenBLAS on Linux)
# =============================================================================
ifeq ($(UNAME_S),Darwin)
blas test-cpu-attention test-cpu-conv: CFLAGS = $(CFLAGS_BASE) -DUSE_BLAS -DACCELERATE_NEW_LAPACK
blas test-cpu-attention test-cpu-conv: LDFLAGS += -framework Accelerate
else
blas test-cpu-attention test-cpu-conv: CFLAGS = $(CFLAGS_BASE) -DUSE_BLAS -DUSE_OPENBLAS -I/usr/include/openblas
blas test-cpu-attention test-cpu-conv: LDFLAGS += -lopenblas
endif
blas: clean $(TARGET) $(LIB)
	@echo ""
	@echo "Built with BLAS backend (~30x faster than generic)"

blas-portable:
	@$(MAKE) --no-print-directory blas CPU_ARCH_FLAGS=

# =============================================================================
# Backends: cuda (NVIDIA) and rocm (AMD). iris_cuda.cu builds with nvcc or,
# as HIP, with hipcc. OPENBLAS=1 also uses OpenBLAS for CPU-side work.
# GPU_ARCH overrides the target GPU (default: the GPU of this machine).
# =============================================================================
NVCC ?= nvcc
HIPCC ?= hipcc
CUDA_HOME ?= /usr/local/cuda
ROCM_HOME ?= /opt/rocm
DETECT_OPENBLAS = $(shell (pkg-config --exists openblas 2>/dev/null || printf '#include <cblas.h>\nint main(void){return 0;}\n' | $(CC) -x c - -I/usr/include/openblas -lopenblas -o /dev/null 2>/dev/null) && echo 1)
DEV_CFLAGS = $(CFLAGS_BASE) -DIRIS_DEV $(if $(filter-out 0,$(OPENBLAS)),-DUSE_BLAS -DUSE_OPENBLAS -I/usr/include/openblas)
DEV_BLAS_LIBS = $(if $(filter-out 0,$(OPENBLAS)),-lopenblas)
CUDA_CFLAGS = $(DEV_CFLAGS) -DIRIS_CUDA_UNIFIED
CUDA_PORTABLE_FLAGS = $(shell supported="$$($(NVCC) --list-gpu-arch 2>/dev/null)"; \
	flags=""; last=""; \
	for sm in 61 75 80 86 89 120; do \
		if printf '%s\n' "$$supported" | grep -qx "compute_$$sm"; then \
			flags="$$flags -gencode arch=compute_$$sm,code=sm_$$sm"; last="$$sm"; \
		fi; \
	done; \
	if [ -n "$$last" ]; then flags="$$flags -gencode arch=compute_$$last,code=compute_$$last"; \
	else flags="-arch=native"; fi; \
	printf '%s' "$$flags")
CUDA_ARCH_FLAGS = $(if $(filter portable,$(GPU_ARCH)),$(CUDA_PORTABLE_FLAGS),$(if $(filter sm_%,$(GPU_ARCH)),$(foreach a,$(GPU_ARCH),-gencode arch=compute_$(patsubst sm_%,%,$(a)),code=$(a)),-arch=$(or $(GPU_ARCH),native)))
CUDA_CC = $(NVCC) -O3 $(CUDA_ARCH_FLAGS) -DIRIS_CUDA_UNIFIED

cuda: OPENBLAS ?= $(DETECT_OPENBLAS)
cuda: clean
	@$(MAKE) --no-print-directory $(TARGET) $(LIB) DEV_OBJS="iris_cuda.o iris_cuda_offload.o" CFLAGS="$(CUDA_CFLAGS)" \
		DEV_CC="$(CUDA_CC) -x cu" \
		DEV_LDFLAGS="-L$(CUDA_HOME)/lib64 -lcublas -lcudart -lstdc++ $(DEV_BLAS_LIBS)"
	@echo ""
	@echo "Built with unified CUDA backend$(if $(DEV_BLAS_LIBS), and OpenBLAS)"
	$(if $(DEV_BLAS_LIBS),,@echo "Note: OpenBLAS not detected; CPU and hybrid fallbacks use generic C kernels (install OpenBLAS or pass OPENBLAS=1)")

cuda-portable:
	@$(MAKE) --no-print-directory cuda GPU_ARCH=portable

iris_cuda_offload.o: iris_cuda_offload.cu iris_cuda_offload.h iris_cuda_policy.h iris_dev.h iris_cuda_taef2.cuh iris_taef2.h iris_upscale.h iris.h
	$(DEV_CC) -c -o $@ $<

rocm: OPENBLAS ?= $(DETECT_OPENBLAS)
rocm: clean
	@$(MAKE) --no-print-directory $(TARGET) $(LIB) DEV_OBJS=iris_cuda.o CFLAGS="$(DEV_CFLAGS)" \
		DEV_CC="$(HIPCC) -O3 --offload-arch=$(or $(GPU_ARCH),native) -DIRIS_HIP -x hip" \
		DEV_LDFLAGS="-L$(ROCM_HOME)/lib -lhipblas -lamdhip64 -lstdc++ $(DEV_BLAS_LIBS)"
	@echo ""
	@echo "Built with ROCm backend$(if $(DEV_BLAS_LIBS), and OpenBLAS)"

iris_cuda.o: iris_cuda.cu iris_dev.h iris_cuda_taef2.cuh iris_taef2.h iris.h
	$(DEV_CC) -c -o $@ $<

# =============================================================================
# Backend: mps (Apple Silicon Metal GPU)
# =============================================================================
ifeq ($(UNAME_S),Darwin)
ifeq ($(UNAME_M),arm64)
MPS_CFLAGS = $(CFLAGS_BASE) -DUSE_BLAS -DUSE_METAL -DIRIS_DEV -DACCELERATE_NEW_LAPACK
MPS_OBJCFLAGS = $(MPS_CFLAGS) -fobjc-arc
MPS_LDFLAGS = $(LDFLAGS) -framework Accelerate -framework Metal -framework MetalPerformanceShaders -framework MetalPerformanceShadersGraph -framework Foundation

mps: clean mps-build
	@echo ""
	@echo "Built with MPS backend (Metal GPU acceleration)"

mps-build: $(SRCS:.c=.mps.o) $(CLI_SRCS:.c=.mps.o) iris_metal.o iris_dev_metal.o main.mps.o
	$(CC) $(MPS_CFLAGS) -o $(TARGET) $^ $(MPS_LDFLAGS)
	ar rcs $(LIB) $(SRCS:.c=.mps.o) iris_metal.o iris_dev_metal.o

%.mps.o: %.c iris.h iris_kernels.h
	$(CC) $(MPS_CFLAGS) -c -o $@ $<

# Embed Metal shader source as C array (runtime compilation, no Metal toolchain needed)
iris_shaders_source.h: iris_shaders.metal
	xxd -i $< > $@

iris_metal.o: iris_metal.m iris_metal.h iris_shaders_source.h
	$(CC) $(MPS_OBJCFLAGS) -c -o $@ $<

iris_dev_metal.o: iris_dev_metal.m iris_dev.h
	$(CC) $(MPS_OBJCFLAGS) -c -o $@ $<

else
mps:
	@echo "Error: MPS backend requires Apple Silicon (arm64)"
	@exit 1
endif
else
mps:
	@echo "Error: MPS backend requires macOS"
	@exit 1
endif

# =============================================================================
# Build rules
# =============================================================================
$(TARGET): $(OBJS) $(CLI_OBJS) main.o $(DEV_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(DEV_LDFLAGS)

lib: $(LIB)

$(LIB): $(OBJS) $(DEV_OBJS)
	ar rcs $@ $^

%.o: %.c iris.h iris_kernels.h
	$(CC) $(CFLAGS) -c -o $@ $<

iris_safetensors.o iris_transformer_flux.o: iris_safetensors.h
iris_transformer_flux.o iris_sample.o iris_upscale.o: iris_cuda_offload.h
iris_cuda.o iris_cuda_offload.o $(OBJS) main.o: iris_cuda_policy.h

iris-quantize: iris_quantize.c iris_safetensors.c iris_safetensors.h
	$(CC) -O3 -Wall -Wextra -o $@ iris_quantize.c iris_safetensors.c $(LDFLAGS)

# Debug build
debug: CFLAGS = $(DEBUG_CFLAGS)
debug: LDFLAGS += -fsanitize=address
debug: clean $(TARGET)

# =============================================================================
# Test and utilities
# =============================================================================
test:
	@python3 run_test.py --flux-binary ./$(TARGET)

test-quick:
	@python3 run_test.py --flux-binary ./$(TARGET) --quick

.PHONY: test-cpu-int8 test-cpu-attention test-cpu-conv
test-cpu-conv:
	@set -e; tmp=$$(mktemp -d); trap 'rm -f "$$tmp/test"; rmdir "$$tmp"' EXIT; \
	$(CC) $(CFLAGS) -I. debug/test_cpu_conv.c $(filter-out iris_vae.c,$(SRCS)) $(LDFLAGS) -pthread -o "$$tmp/test"; \
	OPENBLAS_NUM_THREADS=3 "$$tmp/test"

test-cpu-attention:
	@set -e; tmp=$$(mktemp -d); trap 'rm -f "$$tmp/test"; rmdir "$$tmp"' EXIT; \
	$(CC) $(CFLAGS) -I. debug/test_cpu_attention.c $(filter-out iris_transformer_flux.c,$(SRCS)) $(LDFLAGS) -pthread -o "$$tmp/test"; \
	OPENBLAS_NUM_THREADS=3 "$$tmp/test"

test-cpu-int8:
	@set -e; tmp=$$(mktemp -d); trap 'rm -f "$$tmp/test"; rmdir "$$tmp"' EXIT; \
	$(CC) $(filter-out -march=%,$(CFLAGS_BASE)) -I. -DUSE_OPENBLAS \
		debug/test_cpu_int8.c iris_cpu_int8.c -pthread -lm -o "$$tmp/test"; \
	"$$tmp/test"

.PHONY: test-compact test-downloads test-taef2 test-reference-cache test-predictions test-schedules test-upscale test-cuda-attention test-cuda-workspace test-cuda-layout test-cuda-conv
test-cuda-workspace:
	@set -e; tmp=$$(mktemp -d); trap 'rm -f "$$tmp/test"; rmdir "$$tmp"' EXIT; \
	$(NVCC) -O3 -arch=$(or $(GPU_ARCH),native) debug/test_cuda_workspace.cu -L$(CUDA_HOME)/lib64 -lcublas -o "$$tmp/test"; \
	IRIS_CUDA_OFFLOAD_MIB=64 "$$tmp/test"

test-cuda-attention test-cuda-layout test-cuda-conv: test-cuda-%: debug/test_cuda_%.cu
	@set -e; tmp=$$(mktemp -d); trap 'rm -f "$$tmp/test"; rmdir "$$tmp"' EXIT; \
	$(NVCC) -O3 -arch=$(or $(GPU_ARCH),native) $< -L$(CUDA_HOME)/lib64 -lcublas -o "$$tmp/test"; \
	IRIS_CUDA_OFFLOAD_MIB=640 "$$tmp/test"

QUALITY_DIR ?= iris-lite-quality
FAST_DIR ?= iris-lite-fast
.PHONY: test-cuda-compact test-cuda-bf16 test-cuda-policy
test-cuda-policy:
	@set -e; tmp=$$(mktemp -d); trap 'rm -f "$$tmp/test"; rmdir "$$tmp"' EXIT; \
	$(CC) $(CFLAGS_BASE) -I. debug/test_cuda_policy.c -o "$$tmp/test"; "$$tmp/test"

test-cuda-compact test-cuda-bf16: OPENBLAS ?= $(DETECT_OPENBLAS)
test-cuda-compact test-cuda-bf16:
	@set -e; tmp=$$(mktemp -d); trap 'rm -f "$$tmp/test" "$$tmp/backend.o" "$$tmp/hybrid.o"; rmdir "$$tmp"' EXIT; \
	$(CUDA_CC) -c iris_cuda.cu -o "$$tmp/backend.o"; \
	$(CUDA_CC) -c iris_cuda_offload.cu -o "$$tmp/hybrid.o"; \
	$(CC) $(CUDA_CFLAGS) -I. -I$(CUDA_HOME)/include debug/test_cuda_streaming.c $(SRCS) "$$tmp/backend.o" "$$tmp/hybrid.o" \
		-Wl,--wrap=iris_dev_memory_available -Wl,--wrap=iris_dev_restage_int8 -Wl,--wrap=iris_dev_restage \
		-Wl,--wrap=iris_dev_alloc -Wl,--wrap=iris_cuda_offload_single_block \
		-Wl,--wrap=iris_dev_upload -Wl,--wrap=safetensors_get_f32 \
		-Wl,--wrap=cudaMemcpy2DAsync -Wl,--wrap=iris_cuda_device_taef2 \
		-L$(CUDA_HOME)/lib64 -lcublas -lcudart -lstdc++ $(DEV_BLAS_LIBS) $(LDFLAGS) -o "$$tmp/test"; \
	IRIS_CUDA_MODE=auto "$$tmp/test" $(if $(filter test-cuda-bf16,$@),bf16 "$(MODEL_DIR)",compact "$(QUALITY_DIR)")

test-compact:
	@python3 debug/test_fast.py "$(FAST_DIR)" "$(QUALITY_DIR)" --binary ./$(TARGET) $(if $(filter 1,$(SHARED)),--shared)

test-upscale:
	@python3 debug/test_upscale.py ./$(TARGET)

test-downloads:
	@python3 debug/test_download.py

test-predictions:
	@set -e; tmp=$$(mktemp -d); trap 'rm -f "$$tmp/test"; rmdir "$$tmp"' EXIT; \
	$(CC) $(CFLAGS_BASE) -DGENERIC_BUILD -I. debug/test_predictions.c $(filter-out iris_sample.c,$(SRCS)) $(LDFLAGS) -o "$$tmp/test"; \
	"$$tmp/test"

test-reference-cache:
	@set -e; tmp=$$(mktemp -d); trap 'rm -f "$$tmp/test"; rmdir "$$tmp"' EXIT; \
	$(CC) $(CFLAGS_BASE) -DGENERIC_BUILD -I. debug/test_reference_cache.c $(filter-out iris.c,$(SRCS)) $(LDFLAGS) -o "$$tmp/test"; \
	"$$tmp/test"

test-schedules:
	@set -e; tmp=$$(mktemp -d); trap 'rm -f "$$tmp/test"; rmdir "$$tmp"' EXIT; \
	$(CC) $(CFLAGS_BASE) -DGENERIC_BUILD -I. debug/test_schedules.c $(filter-out iris.c,$(SRCS)) $(LDFLAGS) -o "$$tmp/test"; \
	"$$tmp/test"

MODEL_DIR ?= flux-klein-4b
test-taef2:
	@set -e; tmp=$$(mktemp -d); trap 'rm -f "$$tmp/test"; rmdir "$$tmp"' EXIT; \
	$(CC) $(CFLAGS_BASE) -DGENERIC_BUILD -I. debug/test_taef2.c $(SRCS) $(LDFLAGS) -o "$$tmp/test"; \
	"$$tmp/test" "$(MODEL_DIR)"

pngtest:
	@echo "Running PNG compression compare test..."
	@$(CC) $(CFLAGS_BASE) -I. png_compare.c iris_image.c -lm -o /tmp/iris_png_compare
	@/tmp/iris_png_compare images/woman_with_sunglasses.png images/woman_with_sunglasses_compressed2.png
	@/tmp/iris_png_compare images/cat_uncompressed.png images/cat_compressed.png
	@rm -f /tmp/iris_png_compare
	@echo "PNG TEST PASSED"

install: $(TARGET) $(LIB)
	install -d /usr/local/bin
	install -d /usr/local/lib
	install -d /usr/local/include
	install -m 755 $(TARGET) /usr/local/bin/
	install -m 644 $(LIB) /usr/local/lib/
	install -m 644 iris.h /usr/local/include/
	install -m 644 iris_kernels.h /usr/local/include/

clean:
	rm -f $(OBJS) $(CLI_OBJS) *.mps.o iris_metal.o iris_dev_metal.o iris_cuda.o iris_cuda_offload.o main.o $(TARGET) $(LIB)
	rm -f iris_shaders_source.h

info:
	@echo "Platform: $(UNAME_S) $(UNAME_M)"
	@echo "Compiler: $(CC)"
	@echo ""
	@echo "Available backends for this platform:"
	@echo "  generic - Pure C (always available)"
ifeq ($(UNAME_S),Darwin)
	@echo "  blas    - Apple Accelerate"
ifeq ($(UNAME_M),arm64)
	@echo "  mps     - Metal GPU (recommended)"
endif
else
	@echo "  blas    - OpenBLAS (requires libopenblas-dev)"
	@echo "  cuda    - NVIDIA GPU (requires the CUDA toolkit)"
	@echo "  rocm    - AMD GPU (requires ROCm with hipBLAS)"
endif

# =============================================================================
# Dependencies
# =============================================================================
iris.o: iris.c iris.h iris_sample.h iris_kernels.h iris_safetensors.h iris_qwen3.h iris_cuda_offload.h
iris_upscale.o iris_upscale.mps.o: iris_upscale.h iris.h iris_kernels.h
iris.o iris.mps.o: iris_upscale.h
iris_kernels.o: iris_kernels.c iris_kernels.h iris_cuda_offload.h
iris_tokenizer.o: iris_tokenizer.c iris.h
iris_vae.o: iris_vae.c iris.h iris_kernels.h iris_taef2.h
iris_taef2.o: iris_taef2.c iris.h iris_kernels.h iris_taef2.h iris_safetensors.h
iris_vae.mps.o iris_taef2.mps.o: iris_taef2.h
iris_transformer_flux.o: iris_transformer_flux.c iris.h iris_kernels.h iris_safetensors.h iris_dev.h iris_cuda_offload.h
iris_transformer_zimage.o: iris_transformer_zimage.c iris.h iris_kernels.h iris_safetensors.h iris_dev.h
iris_transformer_flux3.o: iris_transformer_flux3.c iris.h iris_kernels.h iris_safetensors.h iris_dev.h
iris_sample.o: iris_sample.c iris.h iris_sample.h iris_kernels.h
iris_image.o: iris_image.c iris.h
iris_safetensors.o: iris_safetensors.c iris_safetensors.h
iris_qwen3.o: iris_qwen3.c iris_qwen3.h iris_safetensors.h iris_cuda_offload.h
iris_qwen3_tokenizer.o: iris_qwen3_tokenizer.c iris_qwen3.h
terminals.o: terminals.c terminals.h iris.h
iris_cli.o: iris_cli.c iris_cli.h iris.h iris_qwen3.h embcache.h linenoise.h terminals.h
linenoise.o: linenoise.c linenoise.h
embcache.o: embcache.c embcache.h
main.o: main.c iris.h iris_kernels.h iris_cli.h terminals.h
