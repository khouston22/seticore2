#include "dedoppler_kernels.h"
#include "taylor.h"

// Dedoppler: drift path SNR kernels

// Update per-frequency top path SNR for one drift/nbox step
__global__ void findTopPathSNRsGPU(const float* path_sums_line, int num_timesteps, int rounded_num_timesteps,
                                    int num_freqs, int path_offset, int drift_block, float* mu,
                                    float* sigma_scale, int nbox, float* top_path_snrs,
                                    int* top_drift_blocks, int* top_path_offsets,
                                    int* top_path_nbox) {
  int freq = blockIdx.x * blockDim.x + threadIdx.x;
  if (freq < 0 || freq >= num_freqs) {
    return;
  }

  float path_scale = 1.f / num_timesteps;

  if (drift_block >= 0) {
    int last_freq = num_freqs - 1 - ((rounded_num_timesteps - 1) * drift_block + path_offset) - nbox;
    if (freq > last_freq) {
      return;
    }
  } else {
    int first_freq = -((rounded_num_timesteps - 1) * drift_block + path_offset) + nbox;
    if (freq < first_freq) {
      return;
    }
  }

  float path_snr = (path_sums_line[freq] * path_scale - mu[freq]) * sigma_scale[freq];
  if (path_snr > top_path_snrs[freq]) {
    top_path_snrs[freq] = path_snr;
    top_drift_blocks[freq] = drift_block;
    top_path_offsets[freq] = path_offset;
    top_path_nbox[freq] = nbox;
  }
}

// Dedoppler: column sum kernels

// Sum spectrogram columns on GPU with scale factor
__global__ void sumColumns(const float* input, float* sums, int num_timesteps, int num_freqs,
                           float scale) {
  int freq = blockIdx.x * blockDim.x + threadIdx.x;
  if (freq < 0 || freq >= num_freqs) {
    return;
  }
  sums[freq] = 0.0f;
  for (int i = freq; i < num_timesteps * num_freqs; i += num_freqs) {
    sums[freq] += input[i];
  }
  sums[freq] *= scale;
}

// Sum spectrogram columns on CPU (reference path)
void sumColumnsCpu(const float* input, float* sums, int num_timesteps, int n_freq) {
  for (int time = 0; time < num_timesteps; time++) {
    if (time == 0) {
      for (int freq = 0; freq < n_freq; freq++) {
        sums[freq] = input[freq];
      }
    } else {
      int in_ofs = time * n_freq;
      for (int freq = 0; freq < n_freq; freq++) {
        sums[freq] += input[in_ofs++];
      }
    }
  }
}

// Launch sumColumns kernel
void launchSumColumns(const float* input, float* sums, int num_timesteps, int num_freqs,
                      float scale) {
  int grid_size = (num_freqs + CUDA_MAX_THREADS - 1) / CUDA_MAX_THREADS;
  sumColumns<<<grid_size, CUDA_MAX_THREADS>>>(input, sums, num_timesteps, num_freqs, scale);
  checkCuda("sumColumns");
}

// Launch findTopPathSNRsGPU kernel
void launchFindTopPathSNRs(const float* path_sums_line, int num_timesteps, int rounded_num_timesteps,
                           int num_freqs, int path_offset, int drift_block, float* mu, float* sigma_scale,
                           int nbox, float* top_path_snrs, int* top_drift_blocks,
                           int* top_path_offsets, int* top_path_nbox) {
  int grid_size = (num_freqs + CUDA_MAX_THREADS - 1) / CUDA_MAX_THREADS;
  findTopPathSNRsGPU<<<grid_size, CUDA_MAX_THREADS>>>(
      path_sums_line, num_timesteps, rounded_num_timesteps, num_freqs, path_offset, drift_block, mu, sigma_scale, nbox,
      top_path_snrs, top_drift_blocks, top_path_offsets, top_path_nbox);
  checkCuda("findTopPathSNRsGPU");
}

namespace {

// One thread owns one output frequency. Neighboring tiles overlap by the
// Taylor lookahead plus the boxcar halo. For short scans we can keep the
// entire tree in registers and shared memory. Longer scans consume the
// existing Taylor output in groups of eight consecutive offsets.
template<int Count, bool Fuse, int Threads>
__global__ void boxcarPeaks(const float* input, int steps, int rows, int channels,
                            int drift, int width, int outputs, float gain,
                            const float* mu, const float* sigma, float* scores,
                            int* blocks, int* offsets, int* widths) {
  __shared__ float tile[Count][Threads];
  int x = threadIdx.x;
  int f = blockIdx.x * outputs + x;
  bool valid = x < outputs && f < channels;
  int start = f - (width - 1) / 2;
  float best = valid ? scores[f] : 0.f;
  int winner = -1;
  float mean = valid ? mu[f] : 0.f;
  float scale = valid ? gain / sigma[f] : 0.f;
  float norm = 1.f / steps;
  float reciprocal = 1.f / width;

  for (int base = 0; base < rows; base += Count) {
    float v[Count], total[Count];
    #pragma unroll
    for (int i = 0; i < Count; ++i) {
      int src = start + (Fuse ? i * drift : 0);
      v[i] = src >= 0 && src < channels ? input[size_t(base + i) * channels + src] : 0.f;
    }
    // Same pairings as taylorOneStepOneChannel with drift already removed.
    // Wrapping only affects unused halo lanes. Keep them in all barriers.
    if (Fuse) {
      #pragma unroll
      for (int len = 2; len <= Count; len *= 2) {
        #pragma unroll
        for (int i = 0; i < Count; ++i) tile[i][x] = v[i];
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < Count; ++i) {
          int row = i / len * len + (i % len) / 2;
          int shift = (i % len + 1) / 2;
          v[i] = tile[row][x] + tile[row + len / 2][(x + shift) & (Threads - 1)];
        }
        __syncthreads();
      }
    }

    // Zero-pad the completed path rows, including the right edge for
    // negative drift. Compose power-of-two segments from low to high bits,
    // retaining both the original pairwise tree and normalization rounding.
    #pragma unroll
    for (int i = 0; i < Count; ++i) {
      if (start < 0 || start >= channels) v[i] = 0.f;
      total[i] = (width & 1) ? v[i] : 0.f;
    }
    for (int bit = 1; bit <= width; bit *= 2) {
      #pragma unroll
      for (int i = 0; i < Count; ++i) tile[i][x] = v[i];
      __syncthreads();
      if (bit > 1 && (width & bit)) {
        int at = (x + (width & (bit - 1))) & (Threads - 1);
        #pragma unroll
        for (int i = 0; i < Count; ++i) total[i] += tile[i][at];
      }
      if (2 * bit <= width) {
        #pragma unroll
        for (int i = 0; i < Count; ++i) v[i] += tile[i][(x + bit) & (Threads - 1)];
      }
      __syncthreads();
    }

    // Strict comparisons in path order retain the earliest tied maximum.
    #pragma unroll
    for (int i = 0; i < Count; ++i) {
      int row = base + i;
      int delta = (rows - 1) * drift + row;
      bool in_band = drift >= 0 ? f <= channels - 1 - delta - width : f >= -delta + width;
      float avg = __fmul_rn(total[i], reciprocal);
      float snr = (avg * norm - mean) * scale;
      if (in_band && snr > best) {
        best = snr;
        winner = row;
      }
    }
  }
  if (valid && winner >= 0) {
    scores[f] = best;
    blocks[f] = drift;
    offsets[f] = winner;
    widths[f] = width;
  }
}

template<int Count, bool Fuse, int Threads = 256>
void launchTile(const float* input, int steps, int rows, int channels, int drift,
                int width, float gain, const float* mu, const float* sigma,
                float* scores, int* blocks, int* offsets, int* widths) {
  int halo = width - 1 + (Fuse ? Count - 1 : 0);
  int outputs = ((Threads - halo) / 32) * 32;
  int grid = (channels + outputs - 1) / outputs;
  boxcarPeaks<Count, Fuse, Threads><<<grid, Threads>>>(input, steps, rows, channels, drift,
      width, outputs, gain, mu, sigma, scores, blocks, offsets, widths);
  checkCuda("boxcarPeaks");
}
}  // namespace

void launchBoxcarPeaks(const float* input, float* scratch1, float* scratch2,
                       int steps, int rows, int channels, int drift,
                       int width, float gain, const float* mu, const float* sigma,
                       float* scores, int* blocks, int* offsets, int* widths) {
  if (rows == 16 && fusesTaylor(rows, width)) {
    launchTile<16, true>(input, steps, rows, channels, drift, width, gain,
                         mu, sigma, scores, blocks, offsets, widths);
  } else if (rows == 8 && fusesTaylor(rows, width)) {
    launchTile<8, true>(input, steps, rows, channels, drift, width, gain,
                        mu, sigma, scores, blocks, offsets, widths);
  } else {
    const float* paths = optimizedTaylorTree(input, scratch1, scratch2, rows, channels, drift);
    if (rows >= 8) {
      launchTile<8, false, 512>(paths, steps, rows, channels, drift, width, gain,
                                mu, sigma, scores, blocks, offsets, widths);
    } else {
      launchTile<2, false, 512>(paths, steps, rows, channels, drift, width, gain,
                                mu, sigma, scores, blocks, offsets, widths);
    }
  }
}
