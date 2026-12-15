#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <numeric>
#include <vector>

#include <fmt/core.h>

#include "boxcar.h"
#include "broadband_detector.h"
#include "dedoppler.h"
#include "dedoppler_kernels.h"
#include "taylor.h"
#include "util.h"

using namespace std;

Dedopplerer::Dedopplerer(int num_timesteps, int num_channels, double foff, double tsamp,
                         bool has_dc_spike)
    : num_timesteps(num_timesteps),
      num_channels(num_channels),
      foff(foff),
      tsamp(tsamp),
      has_dc_spike(has_dc_spike),
      print_hits(false),
      debug(0),
      rounded_num_timesteps(roundUpToPowerOfTwo(num_timesteps)),
      drift_timesteps(roundUpToPowerOfTwo(num_timesteps) - 1),
      config_(),
      subband_(num_channels),
      stamp_(DedopplerConfig::kStampNFreqMax, roundUpToPowerOfTwo(num_timesteps)) {
  assert(num_timesteps > 1);

  drift_rate_resolution = 1e6 * foff / (drift_timesteps * tsamp);

  cudaMalloc(&gpu_column_sums, num_channels * sizeof(float));
  cudaMallocHost(&cpu_column_sums, num_channels * sizeof(float));
  checkCuda("Dedopplerer column_sums malloc");

  cudaMalloc(&gpu_top_path_snrs, num_channels * sizeof(float));
  cudaMallocHost(&cpu_top_path_snrs, num_channels * sizeof(float));
  checkCuda("Dedopplerer top_path_snrs malloc");

  cudaMalloc(&gpu_top_drift_blocks, num_channels * sizeof(int));
  cudaMallocHost(&cpu_top_drift_blocks, num_channels * sizeof(int));
  checkCuda("Dedopplerer top_drift_blocks malloc");

  cudaMalloc(&gpu_top_path_offsets, num_channels * sizeof(int));
  cudaMallocHost(&cpu_top_path_offsets, num_channels * sizeof(int));
  checkCuda("Dedopplerer top_path_offsets malloc");

  cudaMalloc(&gpu_top_path_Nbox, num_channels * sizeof(int));
  cudaMallocHost(&cpu_top_path_Nbox, num_channels * sizeof(int));
  checkCuda("Dedopplerer top_path_Nbox malloc");
}

// Short fused searches never materialize the Taylor plane. Allocate scratch
// only for the conventional tree, including independent incoherent reads.
void Dedopplerer::ensureTaylorBuffers() {
  if (buffer1) return;
  size_t bytes = size_t(num_channels) * rounded_num_timesteps * sizeof(float);
  cudaMalloc(&buffer1, bytes);
  checkCuda("Dedopplerer buffer1 malloc");
  cudaMalloc(&buffer2, bytes);
  checkCuda("Dedopplerer buffer2 malloc");
}

Dedopplerer::~Dedopplerer() {
  if (buffer1) cudaFree(buffer1);
  if (buffer2) cudaFree(buffer2);
  cudaFree(gpu_column_sums);
  cudaFreeHost(cpu_column_sums);
  cudaFree(gpu_top_path_snrs);
  cudaFreeHost(cpu_top_path_snrs);
  cudaFree(gpu_top_drift_blocks);
  cudaFreeHost(cpu_top_drift_blocks);
  cudaFree(gpu_top_path_offsets);
  cudaFreeHost(cpu_top_path_offsets);
  cudaFree(gpu_top_path_Nbox);
  cudaFreeHost(cpu_top_path_Nbox);
}

bool screen_hit1(const NBdet& det) {
  // returns true if detection features met
  double blockSkClip_limit = 2.;
  double drift_rate_low = -.1; // Hz/sec
  double drift_rate_high = .1;
  double hit_sk_limit = 15.;
  bool hit_ok = true;
  bool special_case = true;

  // define bandpass regions requiring separate treatment
  if ((det.freq_MHz1>=790.) && (det.freq_MHz1<=880.)) { // blc47
    hit_sk_limit = 3.;
    if ((det.freq_MHz1>=822.) && (det.freq_MHz1<=828.)) { 
      blockSkClip_limit = 1.5;
      drift_rate_low = -.5;
    } else if ((det.freq_MHz1>=855.) && (det.freq_MHz1<=860.)) { 
      blockSkClip_limit = 1.5;
    }
  } else if ((det.freq_MHz1>=1130.) && (det.freq_MHz1<=1260.)) { // blc75
    hit_sk_limit = 3.;
    if ((det.freq_MHz1>=1160.) && (det.freq_MHz1<=1220.)) { 
      drift_rate_low = -.5;
    }
  } else if ((det.freq_MHz1>=1525.) && (det.freq_MHz1<=1585.)) { // L1 GNSS blc73
    drift_rate_high = .5;
    drift_rate_low = -.5;
    hit_sk_limit = 3.;
  } else if ((det.freq_MHz1>=1600.) && (det.freq_MHz1<=1605.)) { // blc73
    blockSkClip_limit = 1.5;
  } else if ((det.freq_MHz1>=2125.) && (det.freq_MHz1<=2245.)) { // blc40
    drift_rate_high = .20;
    drift_rate_low = -.20;
  } else if ((det.freq_MHz1>=2245.) && (det.freq_MHz1<=2255.)) { // blc40
    hit_ok = false;
  } else if ((det.freq_MHz1>=3740.) && (det.freq_MHz1<=3945.)) { // blc35
    drift_rate_low = -.10;
  } else if ((det.freq_MHz1>=3960.) && (det.freq_MHz1<=3985.)) { // blc35
    drift_rate_high = .35;
    drift_rate_low = -.35;
  } else if ((det.freq_MHz1>=4175.) && (det.freq_MHz1<=4195.)) { // blc34
    drift_rate_low = -.10;
  } else if ((det.freq_MHz1>=4195.) && (det.freq_MHz1<=4200.)) { // blc34
    drift_rate_low = -.20;
  } else if ((det.freq_MHz1>=5055.) && (det.freq_MHz1<=5070.)) { // blc30
    hit_sk_limit = 2.;
  } else if ((det.freq_MHz1>=6183.) && (det.freq_MHz1<=6190.)) { // blc20
    blockSkClip_limit = 1.5;
  } else if ((det.freq_MHz1>=7310.) && (det.freq_MHz1<=7320.)) { // blc10
    hit_sk_limit = 2.;
  } else if ((det.freq_MHz1>=7423.) && (det.freq_MHz1<=7430.)) { // blc05
    hit_ok = false;
  } else if ((det.freq_MHz1>=7623.) && (det.freq_MHz1<=7630.)) { // blc04
    hit_ok = false;
  } else if ((det.freq_MHz1>=8150.) && (det.freq_MHz1<=8310.)) { // blc00
    drift_rate_low = -.10;
  } else if ((det.freq_MHz1>=8330.) && (det.freq_MHz1<=8380.)) { // blc00
    hit_sk_limit = 2.;
  } else if ((det.freq_MHz1>=8435.) && (det.freq_MHz1<=8440.)) { // blc00
    hit_ok = false;
  } else if ((det.freq_MHz1>=8990.) && (det.freq_MHz1<=9002.)) { // blc30
    hit_sk_limit = 2.;
  } else if ((det.freq_MHz1>=10120.) && (det.freq_MHz1<=10127.)) { // blc20
    hit_sk_limit = 2.;
  } else if ((det.freq_MHz1>=10740.) && (det.freq_MHz1<=10775.)) { // blc12
    drift_rate_low = -.15;
  } else if ((det.freq_MHz1>=10876.) && (det.freq_MHz1<=11025.)) { // blc11 (Starlink downlink)
    drift_rate_low = -.2;
  } else if ((det.freq_MHz1>=11040.) && (det.freq_MHz1<=11065.)) { // blc11
    drift_rate_low = -.1;
  } else if ((det.freq_MHz1>=11085.) && (det.freq_MHz1<=11240.)) { // blc10
    drift_rate_low = -.1;
  } else if ((det.freq_MHz1>=11245.) && (det.freq_MHz1<=11255.)) { // blc10
    hit_sk_limit = 2.;
  } else {
    special_case = false;
  }

  // exclude subbands with excessive block spectral kurtosis (based on clipped data)
  if (det.blockSkClip >= blockSkClip_limit) {
    hit_ok = false;
  }

  // if a broadband segment is detected or in special bandpass region, 
  // exclude hits with drift rates near zero (within drift_rate_low to drift_rate_high)
  if ((det.within_bb_segment)||(special_case)) { 
    if ((det.drift_rate > drift_rate_low) && (det.drift_rate < drift_rate_high)) hit_ok = false;
  }
  
  // exclude hits with high spectral kurtosis
  if (det.hit_sk >= hit_sk_limit) {
    hit_ok = false;
  }

  return hit_ok;
}

size_t Dedopplerer::memoryUsage() const {
  return num_channels * rounded_num_timesteps * sizeof(float) * 2
         + num_channels * (2 * sizeof(float) + 2 * sizeof(int));
}

void Dedopplerer::addIncoherentPower(const FilterbankBuffer& input, vector<DedopplerHit>& hits) {
  assert(input.num_timesteps == rounded_num_timesteps);
  assert(input.num_channels == num_channels);

  if (hits.empty()) return;
  ensureTaylorBuffers();
  sort(hits.begin(), hits.end(), &driftStepsLessThan);

  int drift_shift = rounded_num_timesteps - 1;
  int current_drift_block = INT_MIN;
  const float* taylor_sums = nullptr;

  for (DedopplerHit& hit : hits) {
    int drift_block = static_cast<int>(floor(static_cast<float>(hit.drift_steps) / drift_shift));
    int path_offset = hit.drift_steps - drift_block * drift_shift;
    assert(0 <= path_offset && path_offset < drift_shift);
    assert(drift_block >= current_drift_block);

    if (drift_block > current_drift_block) {
      taylor_sums = optimizedTaylorTree(input.d_sg_data, buffer1, buffer2, rounded_num_timesteps,
                                        num_channels, drift_block);
      current_drift_block = drift_block;
    }

    long power_index = index2d(path_offset, hit.index, num_channels);
    assert(taylor_sums != nullptr);
    cudaMemcpy(&hit.incoherent_power, taylor_sums + power_index, sizeof(float),
               cudaMemcpyDeviceToHost);
  }
}

void Dedopplerer::search(const FilterbankBuffer& input, const FilterbankMetadata& metadata,
                         int beam, int coarse_channel, double max_drift, double min_drift,
                         double snr_threshold, bool do_hit_screen, bool write_BB_hits_to_dat,
                         vector<DedopplerHit>* output) {
  assert(input.num_timesteps == rounded_num_timesteps);
  assert(input.num_channels == num_channels);

  // Setup: drift blocks, channel metadata, timing
  double diagonal_drift_rate = drift_rate_resolution * drift_timesteps;
  double normalized_max_drift = max_drift / abs(diagonal_drift_rate);
  int min_drift_block = floor(-normalized_max_drift);
  int max_drift_block = floor(normalized_max_drift);

  int n_sti, n_lti, n_avg;
  float fs = metadata.foff * 1e6;
  float f1_MHz = metadata.fch1 + (coarse_channel * num_channels) * metadata.foff;
  float f2_MHz = metadata.fch1 + (coarse_channel * num_channels + num_channels - 1) * metadata.foff;

  n_sti = max(1, abs(static_cast<int>(round(metadata.tsamp * fs))));
  n_lti = num_timesteps;
  n_avg = n_sti * n_lti;

  int mid = num_channels / 2;
  int hit_count = 0;
  int stamp_print_count = 0;

  fmt::print("\ncoarse channel {}: {:.3f}-{:.3f} MHz, FFT-size={:.0f}K, n_sti={}, n_lti={}, n_avg={}, "
             "Drift Blocks {} to {}\n",
             coarse_channel, f1_MHz, f2_MHz, num_channels / 1024., n_sti, n_lti, n_avg,
             min_drift_block, max_drift_block);

  long start_ms = timeInMS();
  long start_ms_all = timeInMS();

  // Sum frequency columns (incoherent power spectrum)
  if (!input.managed) {
    cudaMemcpy(input.d_sg_data, input.sg_data, input.bytes, cudaMemcpyHostToDevice);
    checkCuda("cudaMemcpy-d_sg");
  }

  cudaMemsetAsync(gpu_top_path_snrs, 0, num_channels * sizeof(float));
  double t_input_copy_sec = (timeInMS() - start_ms) * .001;
  start_ms = timeInMS();

  float scale = 1.f / num_timesteps;
  launchSumColumns(input.d_sg_data, gpu_column_sums, num_timesteps, num_channels, scale);
  cudaMemcpy(cpu_column_sums, gpu_column_sums, num_channels * sizeof(float),
             cudaMemcpyDeviceToHost);
  checkCuda("sumColumns d->h memcpy");

  double t_sumcols_sec = (timeInMS() - start_ms) * .001;
  start_ms = timeInMS();

  // Replace DC spike and sync corrected bins to GPU

  if (debug >= 3) {
    fmt::print("Column sums: DC vicinity:");
    StatsUtil::printXLr(&cpu_column_sums[mid], 100, 1.0);
  }

  if (DedopplerConfig::kDcReplaceEnable) {
    StatsUtil::replaceDcSpike(&cpu_column_sums[mid], DedopplerConfig::kDcReplaceOfs,
                              DedopplerConfig::kDcMeanPts);
  }

  if (debug >= 3) {
    fmt::print("Column sums: DC vicinity after replacement:");
    StatsUtil::printXLr(&cpu_column_sums[mid], 100, 1.0);
  }

  cudaMemcpy(&gpu_column_sums[mid - DedopplerConfig::kDcReplaceOfs],
             &cpu_column_sums[mid - DedopplerConfig::kDcReplaceOfs],
             (2 * DedopplerConfig::kDcReplaceOfs + 1) * sizeof(float), cudaMemcpyHostToDevice);
  checkCuda("sumColumns DC h->d memcpy");

  for (int i_time = 0; i_time < num_timesteps; i_time++) {
    cudaMemcpy(&input.d_sg_data[i_time * num_channels + mid - DedopplerConfig::kDcReplaceOfs],
               &cpu_column_sums[mid - DedopplerConfig::kDcReplaceOfs],
               (2 * DedopplerConfig::kDcReplaceOfs + 1) * sizeof(float), cudaMemcpyHostToDevice);
  }
  checkCuda("d_sg_data DC h->d memcpy");

  // Subband normalization: first pass stats

  int n_subband = SubbandNormalizer::chooseSubbandCount(num_channels);
  int nf_subband = num_channels / n_subband;
  if (nf_subband < SubbandNormalizer::kMinFreqPerSubband) {
    fmt::print("Warning: #subbands={}, freq bins per subband={} vs. {} desired\n", n_subband,
               nf_subband, SubbandNormalizer::kMinFreqPerSubband);
  }

  float subband_limit[SubbandNormalizer::kNominalSubbands];
  float sigma_clip_high_limit = 3.0f;
  float* subband_work = static_cast<float*>(malloc(num_channels * sizeof(float)));
  float f0_sb_MHz = metadata.fch1 + (coarse_channel * num_channels + nf_subband / 2) * metadata.foff;
  float df_sb_MHz = nf_subband * metadata.foff;

  float* cpu_subband_mean = subband_.cpuSubbandMean();
  float* cpu_subband_std = subband_.cpuSubbandStd();

  fmt::print("\nFFT-size={:.0f}K, n_subband={}, Nf_subband={} => {:.0f} Hz/subband:\n",
             num_channels / 1024., n_subband, nf_subband, nf_subband * fs);

  // calculate & save original subband mean before normalization
  subband_.multipassMeanStd(cpu_column_sums, num_channels, n_subband, sigma_clip_high_limit, subband_work,
                            cpu_subband_mean, cpu_subband_std, subband_limit);

  float subband_mean0[SubbandNormalizer::kNominalSubbands];
  memcpy(subband_mean0, cpu_subband_mean, n_subband * sizeof(float));

  // check on overall mu/std ratio if single subband were used

  float mu, std_dev;
  subband_.multipassMeanStd(cpu_column_sums, num_channels, 1, sigma_clip_high_limit, subband_work, &mu,
                            &std_dev, subband_limit);
  if (debug>=1) {
    fmt::print("Coarse Channel {} Single Subband mean={:6.3f} std_dev={:6.3f} mean/std={:6.3f} vs {:6.3f}\n",
             coarse_channel, mu, std_dev, mu / std_dev, sqrt(2 * n_avg));
  }

  double t_stats_sec = (timeInMS() - start_ms) * .001;
  start_ms = timeInMS();

  // interpolate mean from n_subband to num_channels within GPU

  cudaMemcpy(subband_.gpuSubbandMean(), cpu_subband_mean, n_subband * sizeof(float),
             cudaMemcpyHostToDevice);
  checkCuda("cudaMemcpy-gpu_subband_mean");
  float* gpu_mu_vector = subband_.gpuMuStdWork();
  subband_.interpolateToFreqGpu(gpu_mu_vector, num_channels, subband_.gpuSubbandMean(), n_subband);

  if (debug >= 4 && coarse_channel == 0) {
    float* cpu_mu_vector = subband_.cpuMuStdWork();
    cudaMemcpy(cpu_mu_vector, gpu_mu_vector, num_channels * sizeof(float),
               cudaMemcpyDeviceToHost);
    checkCuda("cudaMemcpy-mu_vector");
    fmt::print("\nn_subband={} interpolated mean values:\n", n_subband);
    StatsUtil::printXSegmentStride(cpu_mu_vector, n_subband, nf_subband, 1.0);
  }

  // Equalize spectrogram rows and recompute column sums

  for (int i_time = 0; i_time < num_timesteps; i_time++) {
    subband_.equalizeSpectrogramRowGpu(&input.d_sg_data[i_time * num_channels], gpu_mu_vector,
                                       num_channels);
  }

  float scale2 = 1.f / num_timesteps;
  launchSumColumns(input.d_sg_data, gpu_column_sums, num_timesteps, num_channels, scale2);
  cudaMemcpy(cpu_column_sums, gpu_column_sums, num_channels * sizeof(float),
             cudaMemcpyDeviceToHost);
  checkCuda("sumColumns d->h memcpy");

  // check on overall mu/std ratio after normalization

  subband_.multipassMeanStd(cpu_column_sums, num_channels, 1, sigma_clip_high_limit, subband_work, &mu,
                            &std_dev, subband_limit);
  if (debug>=1) {
    fmt::print("Coarse Channel {} Multi-subband mean={:6.3f} std_dev={:6.3f} mean/std={:6.3f} vs {:6.3f}\n\n",
              coarse_channel, mu, std_dev, mu / std_dev, sqrt(2 * n_avg));
  }

  // Calculate mean & std for each subband with sigma clipping after first pass normalization

  subband_.multipassMeanStd(cpu_column_sums, num_channels, n_subband, sigma_clip_high_limit, subband_work,
                            cpu_subband_mean, cpu_subband_std, subband_limit);

  // Calculate mean & std for each subband without sigma clipping       

  float subband_mean_no_clip[SubbandNormalizer::kNominalSubbands];
  float subband_std_no_clip[SubbandNormalizer::kNominalSubbands];
  subband_.calcSubbandMeanStd(cpu_column_sums, num_channels, n_subband, false, subband_limit,
                              subband_work, subband_mean_no_clip, subband_std_no_clip);

  // Broadband detection

  BroadbandDetector bb_detector;
  int n_subband_dilation = 3;

  bb_detector.BroadbandDetect(n_subband, nf_subband, n_subband_dilation, coarse_channel, debug, n_avg,
                              f0_sb_MHz, df_sb_MHz, cpu_column_sums, cpu_subband_mean,
                              cpu_subband_std, subband_mean_no_clip, subband_std_no_clip);

  // Optionally write out BB detections to dat file

  if (write_BB_hits_to_dat) {
    for (int i_bb_det = 0; i_bb_det < bb_detector.nDetections(); i_bb_det++) {
      const BBdet& det = bb_detector.detections()[i_bb_det];
      int freq_idx = det.sb1 * nf_subband;
      DedopplerHit hit(metadata, freq_idx, det.fctr_MHz, det.f1_MHz, det.f2_MHz, 0, 0., det.peak_snr, 0,
                       coarse_channel, num_timesteps, 0., det.peak_blockSkClip, -1., -1.);
      output->push_back(hit);
    }
  }

  // Revise subband std inside BB segments; revise mu/std/sigma_scale

  for (int i_subband = 0; i_subband < n_subband; i_subband++) {
    if (bb_detector.subbandDetected()[i_subband] > 0.f) {
      cpu_subband_std[i_subband] =
          subband_std_no_clip[i_subband] / subband_mean_no_clip[i_subband];
    }
  }

  cudaMemcpy(subband_.gpuSubbandMean(), cpu_subband_mean, n_subband * sizeof(float),
             cudaMemcpyHostToDevice);
  checkCuda("cudaMemcpy-gpu_subband_mean");
  cudaMemcpy(subband_.gpuSubbandStd(), cpu_subband_std, n_subband * sizeof(float),
             cudaMemcpyHostToDevice);
  checkCuda("cudaMemcpy-gpu_subband_std");

  gpu_mu_vector = subband_.gpuMuStdWork();
  subband_.interpolateToFreqGpu(gpu_mu_vector, num_channels, subband_.gpuSubbandMean(), n_subband);
  float* gpu_std_vector = &subband_.gpuMuStdWork()[num_channels];
  subband_.interpolateToFreqGpu(gpu_std_vector, num_channels, subband_.gpuSubbandStd(), n_subband);
  float* gpu_sigma_scale_vector = &subband_.gpuMuStdWork()[2 * num_channels];
  subband_.computeSigmaScaleGpu(gpu_sigma_scale_vector, gpu_std_vector, 1.f, num_channels);

  if (debug >= 2 && coarse_channel == 0) {
    float* cpu_mu_vector = subband_.cpuMuStdWork();
    cudaMemcpy(cpu_mu_vector, gpu_mu_vector, num_channels * sizeof(float),
               cudaMemcpyDeviceToHost);
    checkCuda("cudaMemcpy-mu_vector");
    fmt::print("\nn_subband={} interpolated mean values (x1000):\n", n_subband);
    StatsUtil::printXSegmentStride(cpu_mu_vector, n_subband, nf_subband, 1000.0);
    float* cpu_std_vector = &subband_.cpuMuStdWork()[num_channels];
    cudaMemcpy(cpu_std_vector, gpu_std_vector, num_channels * sizeof(float),
               cudaMemcpyDeviceToHost);
    checkCuda("cudaMemcpy-std_vector");
    fmt::print("\nn_subband={} interpolated std values (x1000):\n", n_subband);
    StatsUtil::printXSegmentStride(cpu_std_vector, n_subband, nf_subband, 1000.0);
    float* cpu_sigma_scale_vector = &subband_.cpuMuStdWork()[2 * num_channels];
    cudaMemcpy(cpu_sigma_scale_vector, gpu_sigma_scale_vector, num_channels * sizeof(float),
               cudaMemcpyDeviceToHost);
    checkCuda("cudaMemcpy-sigma_scale_vector");
    fmt::print("\nn_subband={} interpolated sigma_scale values:\n", n_subband);
    StatsUtil::printXSegmentStride(cpu_sigma_scale_vector, n_subband, nf_subband, 1.0);
  }

  double t_scale_sec = (timeInMS() - start_ms) * .001;
  start_ms = timeInMS();

  // Taylor drift search with boxcar path SNRs

  int n_zp = config_.boxcar.n_zp();
  int max_nbox_bw = 1;
  // int max_nbox_bw = 140;

  max_nbox_bw = min(max_nbox_bw, config_.boxcar.nbox_max());

  for (int drift_block = min_drift_block; drift_block <= max_drift_block; ++drift_block) {

    vector<int> nbox_list =
        BoxcarWorkspace::buildNboxList(drift_block, max_nbox_bw, config_.boxcar.nbox_max());
    
    int nbox_max = nbox_list.back();
    int log2_max_p2 = static_cast<int>(floor(log2(nbox_max)));

    if ((coarse_channel == 0) && (debug>=2)) {
      BoxcarWorkspace::printNboxList(nbox_list, drift_block, config_.boxcar.nbox_max());
    }

    // Multiple widths must keep the original offset-major tie order.
    if (nbox_list.size() == 1 && nbox_max >= 1 && nbox_max <= 255) {
      if (!fusesTaylor(rounded_num_timesteps, nbox_max)) ensureTaylorBuffers();
      launchBoxcarPeaks(input.d_sg_data, buffer1, buffer2, num_timesteps,
                        rounded_num_timesteps, num_channels, drift_block,
                        nbox_max, pow(nbox_max, .40), gpu_mu_vector,
                        gpu_std_vector, gpu_top_path_snrs, gpu_top_drift_blocks,
                        gpu_top_path_offsets, gpu_top_path_Nbox);
      continue;
    }

    ensureTaylorBuffers();
    if (!boxcar_) boxcar_.reset(new BoxcarWorkspace(num_channels, config_.boxcar));
    const float* taylor_sums = optimizedTaylorTree(input.d_sg_data, buffer1, buffer2,
                                                   rounded_num_timesteps, num_channels, drift_block);
    for (int path_offset = 0; path_offset < rounded_num_timesteps; ++path_offset) {
      const float* gpu_nbox_path_sum_line;

      for (int nbox : nbox_list) {
        float nbox_gain = pow(nbox, .40);
        subband_.computeSigmaScaleGpu(gpu_sigma_scale_vector, gpu_std_vector, nbox_gain, num_channels);
        bool P2Sums_init = false;

        if (nbox == 1) {
          gpu_nbox_path_sum_line = &taylor_sums[path_offset * num_channels];
        } else {
          const float* gpu_dd_sums_line = &taylor_sums[path_offset * num_channels];
          if (!P2Sums_init) {
            boxcar_->computeP2SumsGpu(gpu_dd_sums_line, log2_max_p2, n_zp);
            P2Sums_init = true;
          }
          boxcar_->computeSumGpu(nbox, log2_max_p2, n_zp);
          gpu_nbox_path_sum_line = boxcar_->gpuNboxPathSum();
        }

        launchFindTopPathSNRs(gpu_nbox_path_sum_line, num_timesteps, rounded_num_timesteps, num_channels,
                              path_offset, drift_block, gpu_mu_vector, gpu_sigma_scale_vector, nbox,
                              gpu_top_path_snrs, gpu_top_drift_blocks, gpu_top_path_offsets,
                              gpu_top_path_Nbox);
      }
    }
  }

  cudaMemcpy(cpu_top_path_snrs, gpu_top_path_snrs, num_channels * sizeof(float),
             cudaMemcpyDeviceToHost);
  cudaMemcpy(cpu_top_drift_blocks, gpu_top_drift_blocks, num_channels * sizeof(int),
             cudaMemcpyDeviceToHost);
  cudaMemcpy(cpu_top_path_offsets, gpu_top_path_offsets, num_channels * sizeof(int),
             cudaMemcpyDeviceToHost);
  cudaMemcpy(cpu_top_path_Nbox, gpu_top_path_Nbox, num_channels * sizeof(int),
             cudaMemcpyDeviceToHost);
  checkCuda("dedoppler d->h memcpy");

  double t_dd_sec = (timeInMS() - start_ms) * .001;
  start_ms = timeInMS();

  // Find top path SNRs and declare hits

  // window_size is minimum spacing in freq bins between hits
  int window_size = 2 * ceil(normalized_max_drift * drift_timesteps);

  if ((coarse_channel == 0) && (debug >= 1)) {
    fmt::print("\nfoff={:.3f} MHz t_samp={:.3f} sec, n_sti={}, n_lti={}, n_avg={}, n_fft={}\n",
               metadata.foff * 1e6, metadata.tsamp, n_sti, n_lti, n_avg, num_channels);
    fmt::print("drift_rate_resolution={:.3f} drift_timesteps={} diagonal_drift_rate={:.3f}\n",
               drift_rate_resolution, drift_timesteps, diagonal_drift_rate);
    fmt::print("max_drift={:.2f} normalized_max_drift={:.2f} drift_timesteps={} window_size={}=>{:.0f} Hz\n",
               max_drift, normalized_max_drift, drift_timesteps, window_size, window_size * fs);
  }

  const int n_stat_freqs = 20;  // within stamp, calculate SK and other stats on this many adjacent start freqs
  LineStats lstats[n_stat_freqs];
  NBdet det;

  // Scan top path SNRs for drift hits with minimum separation of at least window_size

  for (int i = 0; i * window_size < num_channels; ++i) {
    int candidate_freq_idx = -1;
    float candidate_path_snr = snr_threshold;
    
    for (int j = 0; j < window_size; ++j) {
      int freq_idx = i * window_size + j;
      if (freq_idx >= num_channels) {
        break;
      }
      if (cpu_top_path_snrs[freq_idx] > candidate_path_snr) {
        candidate_freq_idx = freq_idx;
        candidate_path_snr = cpu_top_path_snrs[freq_idx];
      }
    }
    if (candidate_freq_idx < 0) {
      continue;
    }

    int window_end = min(num_channels, candidate_freq_idx + window_size);
    bool found_larger_path_snr = false;
    for (int freq_idx = max(0, candidate_freq_idx - window_size + 1); freq_idx < window_end; ++freq_idx) {
      if (cpu_top_path_snrs[freq_idx] > candidate_path_snr) {
        found_larger_path_snr = true;
        break;
      }
    }

    if (!found_larger_path_snr) {
      det.coarse_channel = coarse_channel;
      det.freq_idx = candidate_freq_idx;
      det.drift_bins = cpu_top_drift_blocks[candidate_freq_idx] * drift_timesteps +
                       cpu_top_path_offsets[candidate_freq_idx];
      det.drift_rate = det.drift_bins * drift_rate_resolution;
      det.snr = candidate_path_snr;
      det.snr_db = 10 * log10(det.snr);
      det.Nbox = cpu_top_path_Nbox[candidate_freq_idx];
      det.freq_MHz1 =
          metadata.fch1 + (coarse_channel * num_channels + candidate_freq_idx) * metadata.foff;
      det.total_drift_MHz = tsamp * drift_timesteps * det.drift_rate * 1e-6;
      det.freq_MHz2 = det.freq_MHz1 + det.total_drift_MHz;
      det.freq_MHz_ctr = (det.freq_MHz1 + det.freq_MHz2) / 2.;

      det.subband_idx = candidate_freq_idx / nf_subband;
      det.within_bb_segment = bb_detector.subbandDetected()[det.subband_idx];
      det.blockSk = bb_detector.blockSk()[det.subband_idx];
      det.blockSkClip = bb_detector.blockSkClip()[det.subband_idx];
      det.hit_sk = 0.;
      det.bw_MHz = 0.;

      float power = 0.f;
      float drift_tol = .05f;

      bool found_hit = false;

      if ((abs(det.drift_rate) >= min_drift) && (abs(det.drift_rate)) <= max_drift + drift_tol) {
        if (do_hit_screen) {
          found_hit = screen_hit1(det);
        } else {
            found_hit = true;
        }
      }

      if (found_hit) {
        
        // extract stamp from GPU (spectrogram submatrix in vicinity of candidate hit) and calculate SK (spectral kurtosis)

        // ensure stamp starts on 128 byte boundary
        int stamp_boundary_quant = 128 / static_cast<int>(sizeof(float));
        int stamp_width =
            stamp_boundary_quant * (DedopplerConfig::kStampNFreqMax / stamp_boundary_quant);
        int stamp_rows = num_timesteps;
        int stamp_start_freq_idx0 = det.freq_idx + det.drift_bins / 2 - stamp_width / 2;
        int stamp_start_freq_idx =
            min(num_channels - stamp_width, max(0, stamp_start_freq_idx0));
        stamp_start_freq_idx = stamp_boundary_quant * (stamp_start_freq_idx / stamp_boundary_quant);
        int hit_start_col = det.freq_idx - stamp_start_freq_idx;
        float drift_bins_per_line = static_cast<float>(det.drift_bins) / drift_timesteps;

        stamp_.extractStampGpu(stamp_.gpuStamp(), input.d_sg_data, num_timesteps, num_channels,
                               stamp_start_freq_idx, stamp_width, 0, stamp_rows, det.Nbox);
        cudaMemcpy(stamp_.cpuStamp(), stamp_.gpuStamp(),
                   stamp_width * stamp_rows * sizeof(float), cudaMemcpyDeviceToHost);
        checkCuda("cudaMemcpy stamp dev to host");

        float mu_noise = cpu_subband_mean[det.subband_idx];
        float std_noise = cpu_subband_std[det.subband_idx];
        int start_row = 0;
        int start_col = hit_start_col - 2;  // stats calc over [hit_start_col-2, hit_start_col-2+n_stat_freqs)
                                            // in debug, can verify that best snr occurs at hit_start_col

        StampAnalyzer::computeSk(stamp_.cpuStamp(), stamp_rows, stamp_width, mu_noise, std_noise,
                                 n_sti, det.Nbox, start_row, stamp_rows, start_col, n_stat_freqs,
                                 drift_bins_per_line, lstats);

        det.hit_sk = lstats[hit_start_col - start_col].sk;
        det.max_min_ratio = lstats[hit_start_col - start_col].max_min_ratio;

        // repeat hit screen with new features if required
        if (do_hit_screen) {
          found_hit = screen_hit1(det);
        }

        if (found_hit) {
          hit_count++;

          if (print_hits) {
            if (hit_count == 1) {
              fmt::print("\n");
            }
            fmt::print("hit {:2d}: chnl {:2d} sb {:3d} {:8d} {:5d} {:10.3f} MHz, {:7.3f} Hz/sec, SNR {:5.2f} dB, BlkSK "
                       "{:5.2f} {:5.2f} ({}), Nbox {}, SK {:5.3f}, maxmin  {:5.3f}\n",
                       hit_count, coarse_channel, det.freq_idx / nf_subband,
                       det.freq_idx - num_channels / 2, det.drift_bins, det.freq_MHz_ctr, det.drift_rate, det.snr_db,
                       det.blockSk, det.blockSkClip, det.within_bb_segment, det.Nbox, det.hit_sk, det.max_min_ratio);
          }

          if (debug >= 3) {
            int hit_end_col = hit_start_col + det.drift_bins;
            int hit_nbox2 = det.Nbox / 2;
            int hit_start_min = hit_start_col - hit_nbox2;
            int hit_end_max = hit_end_col - hit_nbox2 + det.Nbox - 1;
            stamp_print_count++;
            if (stamp_print_count <= 10) {
              stamp_.printHitStampDebug(coarse_channel, hit_count, det.freq_idx, det.drift_bins,
                                        stamp_start_freq_idx, hit_start_col, hit_end_col, det.Nbox,
                                        hit_start_min, hit_end_max, stamp_width, stamp_rows,
                                        drift_bins_per_line, n_stat_freqs, lstats);
            }
          }

          DedopplerHit hit(metadata, det.freq_idx, det.freq_MHz_ctr, det.freq_MHz1, det.freq_MHz2, det.drift_bins,
                           det.drift_rate, det.snr, beam, det.coarse_channel, num_timesteps,
                           power, det.blockSkClip, det.hit_sk, det.max_min_ratio);
          output->push_back(hit);
        }
      }
    }
  }

  free(subband_work);

  double t_log_hits_sec = (timeInMS() - start_ms) * .001;
  double t_search_sec = (timeInMS() - start_ms_all) * .001;

  // Timing summary

  if (debug >= 1) {     
    fmt::print("\nElapsed times: coarse chnl {}, UM {}, fft {}, sti {}, lti {}\n", coarse_channel,
               static_cast<int>(input.managed), num_channels, n_sti, n_lti);
    fmt::print("Input copy:      {:.3f} sec\n", t_input_copy_sec);
    fmt::print("Sum Columns:     {:.3f} sec\n", t_sumcols_sec);
    fmt::print("Stats:           {:.3f} sec\n", t_stats_sec);
    fmt::print("SG norm+BB det:  {:.3f} sec\n", t_scale_sec);
    fmt::print("Taylor+Box GPU:  {:.3f} sec\n", t_dd_sec);
    fmt::print("Log Hits:        {:.3f} sec\n", t_log_hits_sec);
    fmt::print("DeDoppler total: {:.3f} sec\n", t_search_sec);
  }
}
