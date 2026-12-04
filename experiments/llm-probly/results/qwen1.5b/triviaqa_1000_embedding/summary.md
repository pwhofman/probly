Run `qwen1.5b/triviaqa_1000_embedding`, 1000 questions, precision float32

| method | family | access | cost | status | auroc | ci_low | ci_high | vs_best | d_auroc | d_ci_low | d_ci_high | aurc | prr | ece | n_failed | coverage | seconds_per_question |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deg_mat | agreement | text_only | 12 | ok | 0.775 | 0.745 | 0.804 | best | 0.000 | 0.000 | 0.000 | 0.455 | 0.509 |  | 0 |  | 0.000 |
| discrete_semantic_entropy | agreement | text_only | 12 | ok | 0.764 | 0.732 | 0.793 | tied | -0.012 | -0.026 | 0.004 | 0.458 | 0.504 |  | 0 |  | 0.000 |
| eccentricity | agreement | text_only | 12 | ok | 0.767 | 0.736 | 0.796 | tied | -0.008 | -0.018 | 0.002 | 0.459 | 0.500 |  | 0 |  | 0.000 |
| eig_val_laplacian | agreement | text_only | 12 | ok | 0.773 | 0.743 | 0.802 | tied | -0.002 | -0.005 | 0.001 | 0.454 | 0.507 |  | 0 |  | 0.000 |
| num_semantic_sets | agreement | text_only | 12 | ok | 0.763 | 0.731 | 0.793 | tied | -0.013 | -0.027 | 0.003 | 0.457 | 0.502 |  | 0 |  | 0.000 |
| semantic_entropy | agreement | logprobs | 12 | ok | 0.759 | 0.728 | 0.789 | tied | -0.016 | -0.031 | 0.000 | 0.462 | 0.497 |  | 0 |  | 0.017 |
