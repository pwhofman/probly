Run `qwen0.5b/mmlu_200_embedding`, 200 questions, precision float32

| method | family | access | cost | status | auroc | ci_low | ci_high | vs_best | d_auroc | d_ci_low | d_ci_high | aurc | prr | ece | n_failed | coverage | seconds_per_question |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deg_mat | agreement | text_only | 12 | ok | 0.451 | 0.337 | 0.568 | worse | -0.080 | -0.164 | -0.005 | 0.809 | 0.020 |  | 0 |  | 0.000 |
| discrete_semantic_entropy | agreement | text_only | 12 | ok | 0.514 | 0.415 | 0.616 | tied | -0.018 | -0.057 | 0.022 | 0.793 | 0.061 |  | 0 |  | 0.000 |
| eccentricity | agreement | text_only | 12 | ok | 0.531 | 0.432 | 0.631 | best | 0.000 | 0.000 | 0.000 | 0.783 | 0.077 |  | 0 |  | 0.000 |
| eig_val_laplacian | agreement | text_only | 12 | ok | 0.457 | 0.345 | 0.575 | tied | -0.075 | -0.154 | 0.000 | 0.805 | 0.026 |  | 0 |  | 0.000 |
| num_semantic_sets | agreement | text_only | 12 | ok | 0.522 | 0.429 | 0.616 | tied | -0.010 | -0.050 | 0.030 | 0.788 | 0.061 |  | 0 |  | 0.000 |
| semantic_entropy | agreement | logprobs | 12 | ok | 0.495 | 0.387 | 0.603 | tied | -0.036 | -0.093 | 0.017 | 0.801 | 0.045 |  | 0 |  | 0.033 |
