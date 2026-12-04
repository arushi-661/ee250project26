// features.h: the C version of ml/features.py.
//
// It MUST produce the same 71 numbers as the Python code, in the same order,
// or the model trained in Python will see garbage on the wand.
// Check with:  ml/.venv/bin/python ml/tools/check_features_c.py
//
// Order: for each channel (ax ay az gx gy gz amag):
//   mean, std, min, max, range, energy, fft1_2, fft3_5, fft6_10, fft11_32
// then cast duration in seconds as the last number.
#pragma once
#include <math.h>

#define FEAT_RESAMPLE 64
#define FEAT_CHANNELS 7
#define FEAT_PER_CHANNEL 10
#define FEAT_N (FEAT_CHANNELS * FEAT_PER_CHANNEL + 1)   // 71

static const int FEAT_BANDS[4][2] = {{1, 2}, {3, 5}, {6, 10}, {11, 32}};

// Stretch/squash one column of `samples` (n rows x 6) to FEAT_RESAMPLE points,
// using straight-line interpolation (same as numpy.interp on linspace).
static void feat_resample(const float (*samples)[6], int n, int col, float *out) {
  for (int j = 0; j < FEAT_RESAMPLE; j++) {
    if (n == 1) { out[j] = samples[0][col]; continue; }
    float pos = (float)j * (float)(n - 1) / (float)(FEAT_RESAMPLE - 1);
    int i0 = (int)pos;
    if (i0 >= n - 1) { out[j] = samples[n - 1][col]; continue; }
    float frac = pos - (float)i0;
    out[j] = samples[i0][col] + frac * (samples[i0 + 1][col] - samples[i0][col]);
  }
}

// The 10 numbers for one channel of FEAT_RESAMPLE points.
static void feat_channel(const float *x, float *out) {
  const int N = FEAT_RESAMPLE;
  float sum = 0, sumsq = 0, mn = x[0], mx = x[0];
  for (int i = 0; i < N; i++) {
    sum += x[i];
    sumsq += x[i] * x[i];
    if (x[i] < mn) mn = x[i];
    if (x[i] > mx) mx = x[i];
  }
  float mean = sum / N;
  float var = 0;
  for (int i = 0; i < N; i++) var += (x[i] - mean) * (x[i] - mean);
  out[0] = mean;
  out[1] = sqrtf(var / N);        // population std, like numpy's default
  out[2] = mn;
  out[3] = mx;
  out[4] = mx - mn;
  out[5] = sumsq / N;             // energy = mean of squares

  // FFT band energies. A plain DFT of only the bins we need: 32 bins x 64
  // points is ~2000 multiply-adds per channel, a few ms on the ESP32-S3.
  for (int b = 0; b < 4; b++) {
    float e = 0;
    for (int k = FEAT_BANDS[b][0]; k <= FEAT_BANDS[b][1]; k++) {
      float re = 0, im = 0;
      for (int i = 0; i < N; i++) {
        float a = 2.0f * (float)M_PI * k * i / N;
        re += (x[i] - mean) * cosf(a);
        im -= (x[i] - mean) * sinf(a);
      }
      e += (re * re + im * im) / N;
    }
    out[6 + b] = e;
  }
}

// samples: n rows of {ax, ay, az, gx, gy, gz}. out: FEAT_N floats.
static void compute_features(const float (*samples)[6], int n, float duration_s, float *out) {
  float r[FEAT_CHANNELS][FEAT_RESAMPLE];
  for (int c = 0; c < 6; c++) feat_resample(samples, n, c, r[c]);
  for (int j = 0; j < FEAT_RESAMPLE; j++)
    r[6][j] = sqrtf(r[0][j] * r[0][j] + r[1][j] * r[1][j] + r[2][j] * r[2][j]);
  for (int c = 0; c < FEAT_CHANNELS; c++) feat_channel(r[c], out + c * FEAT_PER_CHANNEL);
  out[FEAT_N - 1] = duration_s;
}
