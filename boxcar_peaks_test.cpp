// Differential GPU regression for the fused single-width search. Link against
// libseticore alongside the existing stand-alone boxcar test.
#include "boxcar.h"
#include "dedoppler_kernels.h"
#include "detection.h"
#include "taylor.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
void check(cudaError_t err) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(err));
    std::exit(1);
  }
}

template<class T>
struct Device {
  T* ptr = nullptr;
  explicit Device(int n) { check(cudaMalloc(&ptr, n * sizeof(T))); }
  ~Device() { cudaFree(ptr); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  void set(const std::vector<T>& values) {
    check(cudaMemcpy(ptr, values.data(), values.size()*sizeof(T), cudaMemcpyHostToDevice));
  }
};

struct Winners {
  Device<float> scores;
  Device<int> blocks, offsets, widths;
  explicit Winners(int n) : scores(n), blocks(n), offsets(n), widths(n) {}
  void reset(int n) {
    std::vector<float> initial(n, 0.f);
    for (int i = 0; i < n; i += 13) initial[i] = 7.f;
    scores.set(initial);
    std::vector<int> empty(n, -999);
    blocks.set(empty);
    offsets.set(empty);
    widths.set(empty);
  }
};

template<class T>
void compare(int rows, int drift, int n, const Device<T>& a, const Device<T>& b, const char* field) {
  std::vector<T> x(n), y(n);
  check(cudaMemcpy(x.data(), a.ptr, n*sizeof(T), cudaMemcpyDeviceToHost));
  check(cudaMemcpy(y.data(), b.ptr, n*sizeof(T), cudaMemcpyDeviceToHost));
  for (int f = 0; f < n; ++f) {
    if (std::memcmp(&x[f], &y[f], sizeof(T))) {
      std::fprintf(stderr, "rows %d drift %d bin %d %s %.10g != %.10g\n",
                   rows, drift, f, field, double(x[f]), double(y[f]));
      std::exit(1);
    }
  }
}

int run(int rows, int n, bool ties, std::mt19937& rng) {
  int steps = ties || rows == 2 ? rows : rows - 1;
  Device<float> input(rows*n), a(rows*n), b(rows*n), mu(n), sigma(n), scale(n);
  Winners reference(n), test(n);
  BoxcarConfig config;
  BoxcarWorkspace box(n, config);
  SubbandNormalizer normalizer(n);
  std::uniform_real_distribution<float> sample(.01f, 5.f);
  std::vector<float> values(rows*n, 0.f), means(n), sigmas(n);
  for (int i = 0; i < steps*n; ++i) values[i] = ties ? 1.f : sample(rng);
  for (int i = 0; i < n; ++i) {
    means[i] = ties ? .5f : sample(rng) * .3f;
    sigmas[i] = ties ? 1.f : sample(rng);
  }
  input.set(values);
  mu.set(means);
  sigma.set(sigmas);

  int count = 0;
  for (int width = 1; width <= 255; ++width) {
    if ((rows != 16 || ties) && width > 5 && width != 127 && width != 128 &&
        width != 129 && width != 255 && (width & (width - 1)) != 0) continue;
    for (int drift : {-width, width-1}) {
      reference.reset(n);
      test.reset(n);
      float gain = std::pow(width, .40);
      const float* paths = optimizedTaylorTree(input.ptr, a.ptr, b.ptr, rows, n, drift);
      for (int off = 0; off < rows; ++off) {
        const float* line = paths + off*n;
        normalizer.computeSigmaScaleGpu(scale.ptr, sigma.ptr, gain, n);
        if (width > 1)
          line = box.filterLineGpu(line, width, int(std::log2(width)));
        launchFindTopPathSNRs(line, steps, rows, n, off, drift, mu.ptr, scale.ptr, width,
                              reference.scores.ptr, reference.blocks.ptr,
                              reference.offsets.ptr, reference.widths.ptr);
      }
      launchBoxcarPeaks(input.ptr, a.ptr, b.ptr, steps, rows, n, drift, width, gain,
                        mu.ptr, sigma.ptr, test.scores.ptr, test.blocks.ptr,
                        test.offsets.ptr, test.widths.ptr);
      compare(rows, drift, n, reference.scores, test.scores, "SNR");
      compare(rows, drift, n, reference.blocks, test.blocks, "block");
      compare(rows, drift, n, reference.offsets, test.offsets, "offset");
      compare(rows, drift, n, reference.widths, test.widths, "width");
      ++count;
    }
  }
  return count;
}
}  // namespace

int main() {
  std::mt19937 rng(20261215);
  int count = 0;
  for (int rows : {2, 4, 8, 16, 32, 64}) {
    count += run(rows, 8193, false, rng);
    count += run(rows, 1024, true, rng);
  }
  std::printf("%d cases passed, bitwise scores and winning paths matched\n", count);
}
