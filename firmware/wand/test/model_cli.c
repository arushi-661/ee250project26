// Runs model.h on the laptop: reads one line of features per cast from
// stdin, prints the class probabilities. Used by ml/export_model.py.
#include <stdio.h>
#include "../src/model.h"

int main(void) {
  float x[MODEL_N_FEATURES], p[MODEL_N_CLASSES];
  for (;;) {
    for (int i = 0; i < MODEL_N_FEATURES; i++)
      if (scanf("%f", &x[i]) != 1) return 0;
    model_predict_proba(x, p);
    for (int c = 0; c < MODEL_N_CLASSES; c++) printf("%.7f%c", p[c], c + 1 < MODEL_N_CLASSES ? ' ' : '\n');
  }
}
