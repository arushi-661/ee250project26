// Runs features.h on the laptop so we can compare it with features.py.
// Reads a cast CSV (t_ms,ax,ay,az,gx,gy,gz) and prints the 71 features.
// Built and run by ml/tools/check_features_c.py.
#include <stdio.h>
#include <stdlib.h>
#include "../src/features.h"

#define MAX_ROWS 1000

int main(int argc, char **argv) {
  if (argc != 2) { fprintf(stderr, "usage: features_cli cast.csv\n"); return 1; }
  FILE *f = fopen(argv[1], "r");
  if (!f) { perror("open"); return 1; }
  static float s[MAX_ROWS][6];
  double t, t0 = 0, t1 = 0;
  int n = 0;
  char line[256];
  fgets(line, sizeof line, f);  // skip header
  while (n < MAX_ROWS && fgets(line, sizeof line, f)) {
    if (sscanf(line, "%lf,%f,%f,%f,%f,%f,%f", &t, &s[n][0], &s[n][1], &s[n][2],
               &s[n][3], &s[n][4], &s[n][5]) == 7) {
      if (n == 0) t0 = t;
      t1 = t;
      n++;
    }
  }
  fclose(f);
  float out[FEAT_N];
  compute_features(s, n, (float)((t1 - t0) / 1000.0), out);
  for (int i = 0; i < FEAT_N; i++) printf("%.6g\n", out[i]);
  return 0;
}
