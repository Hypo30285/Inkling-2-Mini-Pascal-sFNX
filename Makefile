# ============================================================================
# sfnx-inkling2-pascal — Pure-Pascal (sm_61 ONLY) sFNX Engine for Inkling-2-Mini
# Supports GP104 (GTX 1070, P4000, GTX 1080, P5000) and GP102 (1080 Ti, Titan Xp, P6000, P40)
# Zero sm_70+ (Volta/Turing/Ampere/Hopper/Blackwell) code.
# Zero AVX2/FMA3/BMI2/AVX-512 host instructions (Intel Ivy Bridge Xeon E5 v2+ compatible).
# ============================================================================
.DEFAULT_GOAL := build
.PHONY: build engine cli test gui isa-check sass-check clean

# CUDA toolkit discovery (override with CUDA=/path/to/cuda-12.x NVCC=... HOSTCXX=...)
CUDA ?= $(firstword $(wildcard $(CUDA_HOME) $(CUDA_PATH) /usr/local/cuda-12.9 /usr/local/cuda-12.8 /usr/local/cuda) /usr/local/cuda)
NVCC ?= $(CUDA)/bin/nvcc
CUOBJDUMP ?= $(firstword $(wildcard $(CUDA)/bin/cuobjdump $(CUDA)/lib/python3.12/site-packages/triton/backends/nvidia/bin/cuobjdump) cuobjdump)
HOSTCXX ?= $(firstword $(wildcard $(CUDA)/bin/g++ $(CUDA)/bin/x86_64-conda-linux-gnu-g++) $(shell command -v g++-14 2>/dev/null) $(shell command -v g++-13 2>/dev/null) g++)
CUDA_INC := $(if $(wildcard $(CUDA)/targets/x86_64-linux/include/cuda_runtime.h),$(CUDA)/targets/x86_64-linux/include,$(CUDA)/include)

# Strict Pascal sm_61 ONLY (zero >= sm_70 code)
ARCH := 61
INK_NCARD ?= 2
override INK_NCARD := $(strip $(INK_NCARD))
$(if $(filter 1 2 4 8,$(INK_NCARD)),,$(error INK_NCARD must be 1, 2, 4, or 8, got '$(INK_NCARD)'))

# Strict Intel Ivy Bridge (Xeon E5 v2) & newer host ISA
HOST_ISA ?= -march=ivybridge -mtune=ivybridge -mavx -msse4.2 -mf16c -mno-avx2 -mno-fma
CUDA_RPATH := -Xlinker -rpath,$(CUDA)/lib -Xlinker -rpath,$(CUDA)/lib64 -Xlinker -rpath,$(CUDA)/targets/x86_64-linux/lib

NVFLAGS := -O3 -std=c++17 -Isrc \
           -gencode arch=compute_61,code=sm_61 \
           -ccbin $(HOSTCXX) -Wno-deprecated-gpu-targets \
           -DINK_NCARD=$(INK_NCARD) \
           -Xcompiler "$(HOST_ISA) -Wall -Wextra -Wno-unused-parameter" \
           --expt-relaxed-constexpr $(CUDA_RPATH)

CXXFLAGS := -O3 -std=c++17 $(HOST_ISA) -Isrc -pthread -Wall -Wextra -Wno-unused-parameter -DINK_NCARD=$(INK_NCARD) -I$(CUDA_INC)

# Track INK_NCARD across builds
$(shell mkdir -p build bin)
stamp = $(if $(and $(findstring x$(2)x,x$(file <$(1))x),$(findstring x$(file <$(1))x,x$(2)x)),,$(file >$(1),$(2)))
$(call stamp,build/ncard,$(INK_NCARD))

CORE_HDRS := src/platform.hpp src/sm61_ops.cuh src/card_check.hpp src/gguf.hpp \
             src/pf_ring_plan.hpp src/peer_ring.cuh src/peer_probe.hpp src/model.hpp

KERNEL_HDRS := src/inkling_kernels.cuh src/inkling_dense_opt.cuh src/inkling_attn.cuh src/inkling_moe.cuh src/lm_head_6p2.cuh

CORE_OBJS := build/gguf.o build/peer_probe.o build/model.o
ENGINE_OBJS := $(CORE_OBJS) build/dspark.o build/prefill.o build/engine.o

build: engine cli

engine: bin/sfnx-inkling

cli: bin/ink_run bin/vram_balloon

test: bin/unit_tests

gui:
	$(MAKE) -C gui

build/gguf.o: src/gguf.cpp src/gguf.hpp src/platform.hpp build/ncard
	$(HOSTCXX) $(CXXFLAGS) -c $< -o $@

build/peer_probe.o: src/peer_probe.cu src/peer_probe.hpp src/peer_ring.cuh src/sm61_ops.cuh build/ncard
	$(NVCC) $(NVFLAGS) -c $< -o $@

build/model.o: src/model.cpp $(CORE_HDRS) src/lm_head_6p2.cuh src/sampler.hpp build/ncard
	$(HOSTCXX) $(CXXFLAGS) -c $< -o $@

build/dspark.o: src/dspark.cu src/dspark.hpp $(CORE_HDRS) $(KERNEL_HDRS) build/ncard
	$(NVCC) $(NVFLAGS) -Xptxas="-v" -c $< -o $@

build/prefill.o: src/prefill.cu src/engine.hpp $(CORE_HDRS) $(KERNEL_HDRS) build/ncard
	$(NVCC) $(NVFLAGS) -Xptxas="-v" -c $< -o $@

build/engine.o: src/engine.cu src/engine.hpp src/dspark.hpp $(CORE_HDRS) $(KERNEL_HDRS) build/ncard
	$(NVCC) $(NVFLAGS) -Xptxas="-v" -c $< -o $@

bin/sfnx-inkling: src/main_server.cpp $(ENGINE_OBJS) src/engine.hpp src/dspark.hpp src/suffix_ngram.hpp
	$(NVCC) $(NVFLAGS) $< $(ENGINE_OBJS) -lpthread -o $@

bin/ink_run: tools/ink_run.cpp $(ENGINE_OBJS) src/engine.hpp src/dspark.hpp
	$(NVCC) $(NVFLAGS) $< $(ENGINE_OBJS) -lpthread -o $@

bin/vram_balloon: tools/vram_balloon.cu
	$(NVCC) -O2 -gencode arch=compute_61,code=sm_61 -ccbin $(HOSTCXX) -Wno-deprecated-gpu-targets $< -o $@

bin/unit_tests: tools/unit_tests.cu $(CORE_OBJS) $(KERNEL_HDRS) src/suffix_ngram.hpp
	$(NVCC) $(NVFLAGS) -Xptxas="-v" $< $(CORE_OBJS) -lpthread -o $@

sass-check: bin/ink_run
	@echo "=== Pure Pascal sm_61 Audit (0 HMMA/MMA / 0 HFMA2/HMUL2/f16x2 / >0 dp4a) ==="
	@if command -v "$(CUOBJDUMP)" >/dev/null 2>&1 || [ -x "$(CUOBJDUMP)" ]; then \
	  arches=$$($(CUOBJDUMP) --list-elf bin/ink_run | grep -o 'sm_[0-9]*' | sort -u | tr '\n' ' '); \
	  echo "Embedded CUDA arches: $$arches"; \
	  test "$$(echo $$arches | tr -s ' ' | sed 's/^ //;s/ $$//')" = "sm_61"; \
	  $(CUOBJDUMP) --dump-sass bin/ink_run > build/ink_run.sass; \
	  mma=$$(grep -cE '\b(HMMA|IMMA|BMMA|DMMA|QGMMA)\b' build/ink_run.sass || true); \
	  f16x2=$$(grep -cE '\b(HFMA2|HMUL2|HADD2)\b' build/ink_run.sass || true); \
	  dp4a=$$(grep -cE '\b(IDP4A|IDP\.4A)\b' build/ink_run.sass || true); \
	  rm -f build/ink_run.sass; \
	  echo "SASS: HMMA/IMMA=$$mma HFMA2/HMUL2/HADD2=$$f16x2 IDP4A=$$dp4a"; \
	  test "$$mma" -eq 0 && test "$$f16x2" -eq 0 && test "$$dp4a" -gt 0; \
	else \
	  $(NVCC) -O3 -std=c++17 -Isrc -arch=sm_61 -ccbin $(HOSTCXX) -Wno-deprecated-gpu-targets -DINK_NCARD=$(INK_NCARD) --expt-relaxed-constexpr -ptx src/engine.cu -o build/engine_audit.ptx; \
	  $(NVCC) -O3 -std=c++17 -Isrc -arch=sm_61 -ccbin $(HOSTCXX) -Wno-deprecated-gpu-targets -DINK_NCARD=$(INK_NCARD) --expt-relaxed-constexpr -ptx src/dspark.cu -o build/dspark_audit.ptx; \
	  tgts=$$(grep -h '^\.target ' build/engine_audit.ptx build/dspark_audit.ptx | sort -u | tr '\n' ' '); \
	  echo "PTX targets: $$tgts"; \
	  echo "$$tgts" | grep -q '^\.target sm_61 *$$'; \
	  mma=$$(grep -chE '\b(mma\.sync|wmma\.|wgmma\.)' build/engine_audit.ptx build/dspark_audit.ptx | awk '{s+=$$1} END{print s}'); \
	  f16x2=$$(grep -chE '(fma|mul|add)\.rn\.f16x2|\bcp\.async\b|\bmatch\.any\.sync\b|\bnanosleep\b' build/engine_audit.ptx build/dspark_audit.ptx | awk '{s+=$$1} END{print s}'); \
	  dp4a=$$(grep -chE '\bdp4a\.' build/engine_audit.ptx build/dspark_audit.ptx | awk '{s+=$$1} END{print s}'); \
	  echo "PTX: mma=$$mma f16x2/sm70_ops=$$f16x2 dp4a=$$dp4a"; \
	  rm -f build/engine_audit.ptx build/dspark_audit.ptx; \
	  test "$$mma" -eq 0 && test "$$f16x2" -eq 0 && test "$$dp4a" -gt 0; \
	fi

isa-check: bin/ink_run bin/sfnx-inkling
	@for b in bin/ink_run bin/sfnx-inkling; do \
	  cnt=$$(objdump -d "$$b" | grep -cE '\b(vfmadd|vfmsub|vfnmadd|vfnmsub|vpermd|vpermq|vpgather|vpblendd|vpbroadcast|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|vmovdqu64|vpaddd.*zmm)\b' || true); \
	  echo "$$b: banned_host_isa=$$cnt"; \
	  test "$$cnt" -eq 0; \
	done

clean:
	rm -rf build bin
