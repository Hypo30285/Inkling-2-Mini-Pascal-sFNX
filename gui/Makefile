# ============================================================================
# Native Linux GTK3 C++17 Studio GUI (bin/inkling-studio) for sfnx-inkling2-pascal
# Default Host ISA: Intel Ivy Bridge (Xeon E5 v2) & newer
#   - AVX1 + SSE4.2 + F16C ONLY (NO AVX2, FMA3, BMI2, or AVX-512)
# Zero Electron, zero Node.js, zero libgtk-3-dev headers required
# (links directly to system libgtk-3.so.0 ABI).
# ============================================================================

CXX             := g++
HOST_ISA        ?= -march=ivybridge -mtune=ivybridge -mavx -msse4.2 -mf16c -mno-avx2 -mno-fma
CXXFLAGS        := -std=c++17 -O3 -s -Wall -Wextra -Werror $(HOST_ISA)

GTK3_LIBDIR     := $(firstword $(wildcard /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/lib))
GTK3_LIBS       := $(GTK3_LIBDIR)/libgtk-3.so.0 \
                   $(GTK3_LIBDIR)/libgdk-3.so.0 \
                   $(GTK3_LIBDIR)/libgobject-2.0.so.0 \
                   $(GTK3_LIBDIR)/libglib-2.0.so.0 \
                   -lpthread

PREFIX          ?= $(HOME)/.local
STUDIO_BIN      := ../bin/inkling-studio

.PHONY: all studio install test test-live isa-check clean

all: studio

studio: $(STUDIO_BIN)

$(STUDIO_BIN): inkling_studio.cpp mini_json.hpp
	mkdir -p ../bin
	$(CXX) $(CXXFLAGS) inkling_studio.cpp $(GTK3_LIBS) -o $(STUDIO_BIN).tmp
	mv -f $(STUDIO_BIN).tmp $(STUDIO_BIN)

install: $(STUDIO_BIN)
	mkdir -p $(PREFIX)/bin
	install -m 0755 $(STUDIO_BIN) $(PREFIX)/bin/inkling-studio

test: $(STUDIO_BIN)
	$(STUDIO_BIN) --self-test

test-live: $(STUDIO_BIN)
	$(STUDIO_BIN) --self-test-live

isa-check: $(STUDIO_BIN)
	@cnt=$$(objdump -d "$(STUDIO_BIN)" | grep -E '\b(vfmadd|vfmsub|vfnmadd|vfnmsub|vpermd|vpermq|vpgather|vpblendd|vpbroadcast|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|vmovdqu64|vpaddd.*zmm)\b' | wc -l); \
	echo "$(STUDIO_BIN): banned_isa=$$cnt"; \
	test "$$cnt" -eq 0

clean:
	rm -f $(STUDIO_BIN)
