#include "utilities.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cuda_runtime.h>
#include <fstream>
#include <nvml.h>
#include <random>
#include <thread>
#include <thrust/device_ptr.h>
#include <thrust/fill.h>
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

__global__ void occupancyKernel(void *input, long long *timeCycles,
                                size_t *out) {
  size_t data = *(int *)input;

  // Dummy kernel
  long long t0 = clock64();
  data = data * 2 + 1;
  long long t1 = clock64();
  *timeCycles += t1 - t0;
  *out = data;
}

std::pair<std::vector<size_t>, std::vector<long long>> cacheSizeBenchmark() {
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

  for (numElements = 1024; numElements < (1 << 16); numElements += 1024) {
    cycle = timeKernel(setupPtrs, launch) / iterations;
    cycles.push_back(cycle);
    sizeBytes.push_back(numElements * stride);
  }

  return {sizeBytes, cycles};
}

void occupancy() {
  int startingData = 73;
  size_t numBlocks = 1;
  size_t numThreads = 1024;

  CUDA_CHECK(cudaFuncSetAttribute(
      occupancyKernel, cudaFuncAttributePreferredSharedMemoryCarveout,
      cudaSharedmemCarveoutMaxShared));

  auto setup = [&](void *&data) {
    CUDA_CHECK(cudaMalloc((void **)&data, sizeof(int)));
    CUDA_CHECK(
        cudaMemcpy(data, &startingData, sizeof(int), cudaMemcpyHostToDevice));
  };
  auto launch = [&](void *data, long long *timeCycles, size_t *out) {
    occupancyKernel<<<numBlocks, numThreads>>>(data, timeCycles, out);
  };

  timeKernel(setup, launch);
}

void reportCacheSizes(std::span<long long> cycles, std::span<size_t> memory) {
  long long prev = cycles[0];
  size_t level = 1;
  for (size_t i = 1; i < cycles.size(); i++) {
    if (cycles[i] > prev * 1.7) {
      printf("L%lu cache size: %lu bytes\n", level, memory[i]);
      level++;
    }
    prev = cycles[i];
  }
}

#define THROUGHPUT_OUTER 10
#define THROUGHPUT_OPERATIONS 100'000

__global__ void maxThroughput(void *input, long long *timeCycles, size_t *out) {
  float data = (float)*(int *)input;
#pragma unroll
  for (size_t j = 0; j < THROUGHPUT_OUTER; j++) {
    float a = 0.999f; // keeps data finite over 1000 iterations
    float b = 0.5f;
#pragma unroll 64
    for (size_t i = 0; i < THROUGHPUT_OPERATIONS; i++) {
      // asm volatile: the compiler can't fold, merge, or remove these FMAs
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(data) : "f"(a), "f"(b));
    }
  }
  *out = (size_t)data;
}

constexpr size_t THROUGHPUT_BLOCKS = 48 * 1000;
constexpr size_t THROUGHPUT_THREADS = 256;

float throughput() {
  int startingData = 73;
  size_t numBlocks = THROUGHPUT_BLOCKS;
  size_t numThreads = THROUGHPUT_THREADS;

  float ms;

  auto setup = [&](void *&data) {
    CUDA_CHECK(cudaMalloc((void **)&data, sizeof(int)));
    CUDA_CHECK(
        cudaMemcpy(data, &startingData, sizeof(int), cudaMemcpyHostToDevice));
  };
  auto launch = [&](void *data, long long *timeCycles, size_t *out) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    maxThroughput<<<numBlocks, numThreads>>>(data, timeCycles, out);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
  };

  float sum = 0.0f;
  size_t warmUps = 3;
  size_t launches = 10;

  for (size_t i = 0; i < warmUps; i++) {
    timeKernel(setup, launch);
  }

  // Sample the SM clock with NVML on a side thread while the kernels run
  std::atomic<bool> running = true;
  unsigned int maxClock = 0;
  std::thread clockThread([&] {
    nvmlDevice_t device;
    nvmlInit();
    nvmlDeviceGetHandleByIndex(0, &device);
    while (running) {
      unsigned int mhz;
      if (nvmlDeviceGetClockInfo(device, NVML_CLOCK_SM, &mhz) == NVML_SUCCESS) {
        maxClock = std::max(maxClock, mhz);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    nvmlShutdown();
  });

  for (size_t i = 0; i < launches; i++) {
    timeKernel(setup, launch);
    sum += ms;
  }

  running = false;
  clockThread.join();
  printf("Max SM clock during throughput: %u MHz\n", maxClock);
  return sum / launches;
}

// 25,000 blocks x 256 threads x 10 loads x 16 B = 1.024 GB
constexpr size_t BANDWIDTH_BLOCKS = 25'000;
constexpr size_t BANDWIDTH_THREADS = 256;
constexpr size_t BANDWIDTH_STRIDE = 10;

__global__ void maxBandwidth(void *input, long long *timeCycles, size_t *out) {
  size_t index =
      (size_t)blockIdx.x * blockDim.x * BANDWIDTH_STRIDE + threadIdx.x;
  float data = 0;
#pragma unroll
  for (size_t i = 0; i < BANDWIDTH_STRIDE; i++) {
    // 16-byte vector load (LDG.128)
    float4 v = ((const float4 *)input)[index + BANDWIDTH_THREADS * i];
    data += v.x + v.y + v.z + v.w;
  }

  // Condition is never true, but the compiler can't know that, so the load
  // stays live without every thread hammering the same *out address.
  if (data == -1.0f)
    *out = (size_t)data;
}

float bandwidth() {
  float startingData = 73.05;
  size_t numBlocks = BANDWIDTH_BLOCKS;
  size_t numThreads = BANDWIDTH_THREADS;
  size_t stride = BANDWIDTH_STRIDE;

  float ms;

  auto setup = [&](void *&data) {
    CUDA_CHECK(cudaMalloc((void **)&data,
                          sizeof(float4) * numBlocks * numThreads * stride));
    // Fill with floats
    thrust::device_ptr<float> dev_ptr(static_cast<float *>(data));
    thrust::fill(dev_ptr, dev_ptr + 4 * numBlocks * numThreads * stride,
                 startingData);
  };

  auto launch = [&](void *data, long long *timeCycles, size_t *out) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    maxBandwidth<<<numBlocks, numThreads>>>(data, timeCycles, out);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
  };

  float sum = 0.0f;
  size_t warmUps = 3;
  size_t launches = 10;

  for (size_t i = 0; i < warmUps; i++) {
    timeKernel(setup, launch);
  }

  for (size_t i = 0; i < launches; i++) {
    timeKernel(setup, launch);
    sum += ms;
  }
  return sum / launches;
}

std::array<int, 4> smInfo() {

  int dev = 0, blocksPerSM, shmPerSM, threadsPerSM, registersPerSM;
  cudaDeviceGetAttribute(&blocksPerSM, cudaDevAttrMaxBlocksPerMultiprocessor,
                         dev);
  cudaDeviceGetAttribute(&shmPerSM, cudaDevAttrMaxSharedMemoryPerMultiprocessor,
                         dev);
  cudaDeviceGetAttribute(&threadsPerSM, cudaDevAttrMaxThreadsPerMultiProcessor,
                         dev);
  cudaDeviceGetAttribute(&registersPerSM,
                         cudaDevAttrMaxRegistersPerMultiprocessor, dev);

  printf("Blocks per SM: %d\n", blocksPerSM);
  printf("Shared memory per SM: %d bytes\n", shmPerSM);
  printf("Threads per SM: %d\n", threadsPerSM);
  printf("Registers per SM: %d\n", registersPerSM);

  return {blocksPerSM, shmPerSM, threadsPerSM, registersPerSM};
}

// __nanosleep caps a single call at 1 ms, so sleep in several chunks.
#define SIMPLE_SLEEP_NS 1'000'000u // 1 ms per call (the hardware max)
#define SIMPLE_SLEEP_ITERS 5       // ~5 ms total per block

void __global__ simpleKernel(void *input, long long *timeCycles, size_t *out) {
  // Occupy a thread slot for a fixed wall-clock time without using any
  // execution units, so blocks don't slow each other down while they are
  // co-resident. Runtime only grows once blocks can't all fit on the GPU at
  // once. Requires sm_70+ (Volta or newer).
  for (int i = 0; i < SIMPLE_SLEEP_ITERS; i++) {
    __nanosleep(SIMPLE_SLEEP_NS);
  }
  // Keep a side effect so the kernel isn't treated as empty.
  if (threadIdx.x == 0 && blockIdx.x == 0)
    *out = (size_t)*(int *)input;
}

// Returns the number of blocks where there was the biggest jump in latency - 1.
// This # represents the optimal # of blocks for the given blockDim.
size_t concurrency(size_t blockDim) {
  int startingData = 73;
  // increment this to find out what the max # of threads is
  size_t numBlocks = 1;
  // max threads per block is 1024 for most modern GPUs
  size_t numThreads = blockDim;

  float ms;

  auto setup = [&](void *&data) {
    CUDA_CHECK(cudaMalloc((void **)&data, sizeof(int)));
    CUDA_CHECK(
        cudaMemcpy(data, &startingData, sizeof(int), cudaMemcpyHostToDevice));
  };

  auto launch = [&](void *data, long long *timeCycles, size_t *out) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    simpleKernel<<<numBlocks, numThreads>>>(data, timeCycles, out);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
  };

  float max = 0.0f;
  size_t index = 0;
  float prev = 0.0f;
  std::vector<float> times;
  for (numBlocks = 1; numBlocks < 1500; numBlocks++) {
    timeKernel(setup, launch);
    times.push_back(ms / numBlocks - prev);
    if (ms / numBlocks - prev > max && numBlocks != 1) {
      max = ms / numBlocks - prev;
      index = numBlocks;
    }
    prev = ms / numBlocks;
  }
  // index is the first block count that no longer fits on the GPU at once,
  // so index - 1 blocks were co-resident.
  return index - 1;
}

// Simply measuring number of blocks when # of threads/block is 1024
// is not enough to figure out the number of SMs.
// For example: If a GPU can have 2048 threads per SM, concurrency(1024)
// returns #SM * 2. So, we can run concurrency again with a value of 512.
// If GPU is 1024 threads/SM, concurrency(512) == concurrency(1024) * 2:
// #SM = concurrency(1024).
// If GPU is 2048 threads/SM, it will give concurrency(1024) * 4:
// #SM = concurrency(1024) / 2.
// Returns # of SMs and max threads per SM
std::pair<size_t, size_t> reportSMStats() {
  size_t blocks1k = concurrency(1024);
  size_t blocks512 = concurrency(512);
  size_t sms = 0;
  size_t threadsPerSM = 0;

  // In the cases of 1024 thread/SM or 1536 thread/SM blocks1k is the # of SMs
  // since only one block can fit on an SM when using that size.
  if (blocks1k * 2 == blocks512) {
    sms = blocks1k;
    threadsPerSM = 1024;
  } else if (blocks1k * 3 == blocks512) {
    sms = blocks1k;
    threadsPerSM = 1536;
  }
  // This is the case for a 2048 thread/SM chip
  else if (blocks1k * 4 == blocks512) {
    sms = blocks1k / 2;
    threadsPerSM = 2048;
  }
  return {sms, threadsPerSM};
}

// Holds REGS values live in registers for a fixed wall-clock time.
// - Every loop over REGS is fully unrolled and indexed only by compile-time
//   constants, so data[] lives in registers (a runtime index such as
//   data[threadIdx.x] would push the whole array into local memory).
// - The loads are volatile so the compiler must issue all of them before the
//   sleep and cannot sink or rematerialize them afterwards.
// - The sum uses a value read after the sleep (k), so the compiler can't fold
//   the loaded values into the sum early: all REGS values are live across the
//   sleep.
// - The sum is compared against a runtime value, so the compiler cannot prove
//   the values are unused and drop them.
template <size_t REGS>
__global__ void regPressure(void *input, long long *timeCycles, size_t *out) {
  volatile float *in = (volatile float *)input;
  float data[REGS];
#pragma unroll
  for (size_t i = 0; i < REGS; i++)
    data[i] = in[0];

  // Same idea as simpleKernel: occupy the SM for a fixed time without using
  // execution units. Runtime only grows once the blocks no longer fit at once.
  for (int i = 0; i < SIMPLE_SLEEP_ITERS; i++)
    __nanosleep(SIMPLE_SLEEP_NS);

  // k is only known after the sleep (clock read), so no data[i] can be folded
  // into sum early: all REGS values must stay live in registers across the
  // sleep. Without fast-math the compiler can't factor k out of the sum.
  float k = (float)(clock64() & 1);

  float sum = 0.0f;
#pragma unroll
  for (size_t i = 0; i < REGS; i++)
    sum += data[i] * ((float)(i + 1) + k);

  // input[1] holds a value sum never equals, so this store never happens, but
  // the compiler can't know that.
  if (sum == in[1])
    *out = (size_t)sum;
}

// Times one instantiation of regPressure. REGS must be a compile-time constant,
// so this is its own template instead of a runtime loop variable.
template <size_t REGS>
std::pair<int, float> timeRegPressure(size_t numBlocks, size_t numThreads) {
  float startingData[2] = {3.0f, -1.0f};
  float ms = 0.0f;

  // The compiler decides the actual register count, not REGS, so ask for it.
  cudaFuncAttributes attr;
  CUDA_CHECK(cudaFuncGetAttributes(&attr, regPressure<REGS>));

  auto setup = [&](void *&data) {
    CUDA_CHECK(cudaMalloc(&data, sizeof(startingData)));
    CUDA_CHECK(cudaMemcpy(data, startingData, sizeof(startingData),
                          cudaMemcpyHostToDevice));
  };

  auto launch = [&](void *data, long long *timeCycles, size_t *out) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    regPressure<REGS><<<numBlocks, numThreads>>>(data, timeCycles, out);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
  };

  timeKernel(setup, launch); // warm-up (module load, clocks ramping)
  timeKernel(setup, launch);
  return {attr.numRegs, ms};
}

// Expands to timeRegPressure<8>, <16>, ..., <8 * sizeof...(Is)> at compile
// time. This is how a "loop" over template arguments is written.
template <size_t... Is>
std::vector<std::pair<int, float>>
sweepRegPressure(size_t numBlocks, size_t numThreads,
                 std::index_sequence<Is...>) {
  return {timeRegPressure<(Is + 1) * 8>(numBlocks, numThreads)...};
}

// Launches exactly enough threads to fill every SM at full occupancy
// (sms * threadsPerSM). While every thread fits in the register file this is a
// single wave; once regs/thread * threadsPerSM exceeds the register file,
// fewer blocks fit per SM, a second wave is needed and the time steps up.
// Returns the most registers per thread that still allowed full occupancy.
size_t registerPressure(size_t sms, size_t threadsPerSM) {
  // pass max threads/SM as threadsPerSM and # of SMs as sms
  // A block is capped at 1024 threads and 64K registers, so one block of
  // threadsPerSM threads can't launch. Use 256-thread blocks instead:
  // 256 * 255 regs < 64K, so no block is ever rejected outright, and register
  // pressure shows up as fewer resident blocks per SM (a second wave).
  const size_t numThreads = 256;
  const size_t numBlocks = sms * (threadsPerSM / numThreads);

  // REGS = 8, 16, ..., 248 (the hardware max is 255 per thread)
  auto results =
      sweepRegPressure(numBlocks, numThreads, std::make_index_sequence<31>{});

  float base = results[0].second;
  size_t maxRegs = 0;
  // printf("regs/thread  time(ms)\n");
  for (auto [regs, ms] : results) {
    //    printf("%11d  %8.3f%s\n", regs, ms, ms > 1.5f * base ? "  (>1 wave)" :
    //    "");
    if (ms <= 1.5f * base)
      maxRegs = std::max(maxRegs, (size_t)regs);
  }
  return maxRegs;
}

int main(int argc, char **argv) {
  auto [sms, threadsPerSM] = reportSMStats();
  printf(sms == 0 ? "Error finding #SMs\n" : "SMs: %zu\n", sms);
  printf("Max threads per SM: %zu\n", threadsPerSM);

  size_t maxBlocks = concurrency(32);
  printf("Max blocks per SM: %zu\n", maxBlocks / sms);

  float msBw = bandwidth();
  printf("GB/s: %f\n", sizeof(float4) * (double)BANDWIDTH_BLOCKS *
                           BANDWIDTH_THREADS * BANDWIDTH_STRIDE /
                           (msBw * 1e-3) / 1e9);

  float msOps = throughput();
  printf("TFLOPS: %f\n", ((2.0 * THROUGHPUT_BLOCKS * THROUGHPUT_THREADS *
                           THROUGHPUT_OUTER * THROUGHPUT_OPERATIONS) /
                          (msOps * 1e-3)) /
                             1e12);

  auto [cacheSizes, cycles] = cacheSizeBenchmark();
  reportCacheSizes(cycles, cacheSizes);

  size_t regs = registerPressure(sms, threadsPerSM);
  printf("Max regs/thread at full occupancy: %zu\n", regs);
}
