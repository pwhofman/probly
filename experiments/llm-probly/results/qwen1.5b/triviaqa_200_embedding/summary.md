Run `qwen1.5b/triviaqa_200_embedding`, 200 questions, precision float32

| method | family | access | cost | status | auroc | ci_low | ci_high | vs_best | d_auroc | d_ci_low | d_ci_high | aurc | prr | ece | n_failed | coverage | seconds_per_question |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deg_mat | agreement | text_only | 12 | ok | 0.760 | 0.695 | 0.821 | best | 0.000 | 0.000 | 0.000 | 0.465 | 0.463 |  | 0 |  | 0.000 |
| discrete_semantic_entropy | agreement | text_only | 12 | ok | 0.749 | 0.679 | 0.811 | tied | -0.011 | -0.041 | 0.020 | 0.466 | 0.472 |  | 0 |  | 0.032 |
| eccentricity | agreement | text_only | 12 | ok | 0.742 | 0.669 | 0.804 | tied | -0.018 | -0.039 | 0.001 | 0.473 | 0.443 |  | 0 |  | 0.000 |
| eig_val_laplacian | agreement | text_only | 12 | ok | 0.759 | 0.694 | 0.819 | tied | -0.001 | -0.008 | 0.006 | 0.464 | 0.462 |  | 0 |  | 0.000 |
| num_semantic_sets | agreement | text_only | 12 | ok | 0.748 | 0.679 | 0.810 | tied | -0.012 | -0.041 | 0.018 | 0.464 | 0.471 |  | 0 |  | 0.000 |
| semantic_entropy | agreement | logprobs | 12 | ok | 0.744 | 0.674 | 0.809 | tied | -0.015 | -0.050 | 0.017 | 0.465 | 0.466 |  | 0 |  | 0.001 |
