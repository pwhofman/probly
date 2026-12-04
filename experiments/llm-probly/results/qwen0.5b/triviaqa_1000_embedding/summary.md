Run `qwen0.5b/triviaqa_1000_embedding`, 1000 questions, precision float32

| method | family | access | cost | status | auroc | ci_low | ci_high | vs_best | d_auroc | d_ci_low | d_ci_high | aurc | prr | ece | n_failed | coverage | seconds_per_question |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deg_mat | agreement | text_only | 12 | ok | 0.730 | 0.695 | 0.766 | best | 0.000 | 0.000 | 0.000 | 0.685 | 0.419 |  | 0 |  | 0.000 |
| discrete_semantic_entropy | agreement | text_only | 12 | ok | 0.728 | 0.689 | 0.767 | tied | -0.002 | -0.026 | 0.024 | 0.680 | 0.418 |  | 0 |  | 0.001 |
| eccentricity | agreement | text_only | 12 | ok | 0.689 | 0.652 | 0.725 | worse | -0.041 | -0.059 | -0.024 | 0.708 | 0.357 |  | 0 |  | 0.000 |
| eig_val_laplacian | agreement | text_only | 12 | ok | 0.725 | 0.688 | 0.761 | worse | -0.005 | -0.010 | -0.001 | 0.689 | 0.412 |  | 0 |  | 0.000 |
| num_semantic_sets | agreement | text_only | 12 | ok | 0.727 | 0.687 | 0.764 | tied | -0.004 | -0.028 | 0.023 | 0.681 | 0.416 |  | 0 |  | 0.000 |
| semantic_entropy | agreement | logprobs | 12 | ok | 0.724 | 0.685 | 0.764 | tied | -0.006 | -0.032 | 0.021 | 0.682 | 0.412 |  | 0 |  | 0.027 |
