#pragma once

#include "cuda_util.h"

void launchSumColumns(const float* input, float* sums, int num_timesteps, int num_freqs, float scale);

void launchFindTopPathSNRs(const float* path_sums_line, int num_timesteps, int rounded_num_timesteps,
                           int num_freqs, int path_offset, int drift_block, float* mu, float* sigma_scale,
                           int nbox, float* top_path_snrs, int* top_drift_blocks,
                           int* top_path_offsets, int* top_path_nbox);
                           
void sumColumnsCpu(const float* input, float* sums, int num_timesteps, int n_freq);

inline bool fusesTaylor(int rows, int width) {
  return (rows == 8 || rows == 16) && width <= 128;
}

// Search all offsets of a single drift block for one boxcar width (1..255).
void launchBoxcarPeaks(const float* input, float* scratch1, float* scratch2,
                       int steps, int rows, int channels, int drift,
                       int width, float gain, const float* mu, const float* sigma,
                       float* scores, int* blocks, int* offsets, int* widths);
