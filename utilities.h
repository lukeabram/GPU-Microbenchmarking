#pragma once
#include <cstdint>
#include <cstdlib>
#include <ranges>
#include <span>
#include <stdio.h>
#include <stdlib.h>
#include <type_traits>

// Fail fast on any CUDA error.
#define CUDA_CHECK(stmt)                                                       \
  do {                                                                         \
    cudaError_t err = (stmt);                                                  \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA ERROR %s (%d): %s at %s:%d\n", #stmt, int(err),    \
              cudaGetErrorString(err), __FILE__, __LINE__);                    \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

// Simple ANSI colors for PASS/FAIL printing.
#define ANSI_GREEN "\x1b[32m"
#define ANSI_RED "\x1b[31m"
#define ANSI_RESET "\x1b[0m"

template <std::ranges::range R> void printVec(const R &vec) {
  using T = std::ranges::range_value_t<R>;
  printf("[");
  bool comma = false;
  for (auto e : vec) {
    if (comma) {
      printf(", ");
    } else {
      comma = true;
    }
    if constexpr (std::is_arithmetic_v<T>) {
      printf("%lld", static_cast<long long>(e));
    } else
      printf("%p", e);
  }
  printf("]");
  printf("\n");
}

template <typename Setup, typename Launch>
long long timeKernel(Setup &&setup, Launch &&launch) {
  long long *timeCycles = nullptr;
  long long cyclesOut = 0;

  // General purpose data used for benchmark timings
  void *data = nullptr;
  // Used to prevent compiler from optimizing out the kernel
  size_t *out = nullptr;

  // allocate memory
  CUDA_CHECK(cudaMalloc((void **)&timeCycles, sizeof(long long)));
  CUDA_CHECK(cudaMalloc((void **)&out, sizeof(size_t)));
  // Sentinel: if the kernel never writes, we see -1 instead of a silent 0.
  CUDA_CHECK(cudaMemset(timeCycles, 0xFF, sizeof(long long)));

  long long testCount = 10;
  long long avgCycles = 0;
  for (size_t i = 0; i < testCount; i++) {

    // setup
    setup(data);

    // run/time kernel
    launch(data, timeCycles, out);
    CUDA_CHECK(cudaGetLastError()); // launch errors (bad arch, bad config)
    CUDA_CHECK(
        cudaDeviceSynchronize()); // runtime errors (illegal address, ...)

    CUDA_CHECK(cudaMemcpy(&cyclesOut, timeCycles, sizeof(long long),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(data));
    avgCycles += cyclesOut / testCount;
  }
  // free mem
  CUDA_CHECK(cudaFree(timeCycles));
  CUDA_CHECK(cudaFree(out));
  return avgCycles;
}

void writeCsv(const char *path, const std::vector<size_t> &sizes,
              const std::vector<long long> &cycles) {
  std::ofstream file(path);
  file << "size_bytes,cycles\n";
  for (size_t i = 0; i < sizes.size(); i++)
    file << sizes[i] << "," << cycles[i] << "\n";
}