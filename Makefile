# Builds CUDA code
NVCC     ?= nvcc
ARCH     ?= native
CXXSTD   ?= c++20
OPTFLAGS ?= -O3

# NVML (nvidia-ml) is needed for the clock queries in analyze.cu.
# Look in the CUDA toolkit's lib dirs (including the stubs dir, which ships
# libnvidia-ml.so for linking) in addition to the system default paths.
CUDA_HOME ?= $(patsubst %/bin/,%,$(dir $(shell which $(NVCC) 2>/dev/null)))
ifeq ($(CUDA_HOME),)
CUDA_HOME := /usr/local/cuda
endif
LDFLAGS ?= -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/lib64/stubs
LDLIBS  ?= -lnvidia-ml

.PHONY: all clean

all: analyze

analyze: analyze.cu utilities.h Makefile
	$(NVCC) $(OPTFLAGS) -std=$(CXXSTD) -arch=$(ARCH) -o $@ $< $(LDFLAGS) $(LDLIBS)

clean:
	rm -f analyze
