#include "utilities.h"
#include <cuda_runtime.h>
#include <fstream>
#include <ostream>
#include <random>
#include <utility>
#include <vector>

std::vector<void *> sattoloChain(void **d_base, size_t n, size_t stride,
                                 unsigned seed = 42) {
  std::vector<size_t> order(n);
  for (size_t i = 0; i < n; i++)
    order[i] = i;
  std::mt19937_64 rng(seed);
  for (size_t i = n - 1; i > 0; i--) {
    std::uniform_int_distribution<unsigned> dist(0, i - 1);
    std::swap(order[i], order[dist(rng)]);
  }

  size_t step = (stride) / sizeof(void *);
  std::vector<void *> host(n * step, nullptr);
  for (size_t i = 0; i < n; i++) {
    host[i * step] = (void *)(d_base + order[i] * step);
  }
  return host;
}

std::vector<void *> sequentialChain(void **d_base, size_t n, size_t loopback) {
  std::vector<void *> chain(n, nullptr);
  for (size_t i = 0; i < n - 1; i++) {
    chain[i] = (void *)(d_base + i + 1);
  }
  chain[n - 1] = (void *)(d_base + loopback);
  return chain;
}

__global__ void pointerChasing(void **pointers, size_t n, size_t iterations,
                               long long *timeCycles, size_t *out) {
  void **cur = (void **)pointers[0];
  long long t0 = clock64();
  for (size_t i = 0; i < iterations; i++) {
    cur = (void **)*cur;
  }
  long long t1 = clock64();
  *out = (size_t)*cur;
  *timeCycles = t1 - t0;
}

// Used for cache line measurement (not currently benchmarked)
__global__ void pointerChaseRecLastAccess(void **pointers, size_t n,
                                          long long *timeCycles, size_t *out) {
  void **cur = (void **)pointers[0];
  volatile __shared__ size_t sink;
  for (size_t i = 0; i < n - 1; i++) {
    cur = (void **)*cur;
  }
  long long t0 = clock64();
  cur = (void **)*cur; // load value at last pointer's address
  sink = (size_t)cur;  // no dereferene, but relies on cur therefore, the
                       // previous load for cur can't be moved
  long long t1 = clock64();
  *out = sink; // put this value in *out so that it doesn't get
               // optimized away
  *timeCycles = t1 - t0;
}

std::pair<std::vector<size_t>, std::vector<long long>> cacheSizeBenchmark() {
  printf("Cache size:\n");
  std::vector<long long> cycles;
  std::vector<size_t> sizeBytes;
  long long cycle;

  size_t stride = 8;
  size_t numElements = 1; // set per loop iteration below
  const size_t iterations = 1'000'000;

  CUDA_CHECK(cudaFuncSetAttribute(
      pointerChasing, cudaFuncAttributePreferredSharedMemoryCarveout,
      cudaSharedmemCarveoutMaxL1));

  auto setupPtrs = [&](void *&data) {
    CUDA_CHECK(cudaMalloc((void **)&data, numElements * stride));
    std::vector<void *> ptrArr =
        sattoloChain((void **)data, numElements, stride);
    CUDA_CHECK(cudaMemcpy(data, ptrArr.data(), numElements * stride,
                          cudaMemcpyHostToDevice));
  };
  auto launch = [&](void *data, long long *timeCycles, size_t *out) {
    pointerChasing<<<1, 1>>>((void **)data, numElements, iterations, timeCycles,
                             out);
  };

  for (numElements = (1 << 20); numElements < (1 << 23); numElements += 16384) {
    printf("Num elements: %lu\n", numElements);
    cycle = timeKernel(setupPtrs, launch) / iterations;
    cycles.push_back(cycle);
    sizeBytes.push_back(numElements * stride);
  }

  return {sizeBytes, cycles};
}

int main(int argc, char **argv) {
  auto [cacheSizes, cycles] = cacheSizeBenchmark();
}
