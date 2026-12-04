Run `qwen0.5b/triviaqa_200_embedding`, 200 questions, precision float32

| method | family | access | cost | status | auroc | ci_low | ci_high | vs_best | d_auroc | d_ci_low | d_ci_high | aurc | prr | ece | n_failed | coverage | seconds_per_question |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deg_mat | agreement | text_only | 12 | ok | 0.779 | 0.690 | 0.855 | tied | -0.002 | -0.011 | 0.007 | 0.689 | 0.509 |  | 0 |  | 0.000 |
| discrete_semantic_entropy | agreement | text_only | 12 | ok | 0.755 | 0.657 | 0.836 | tied | -0.027 | -0.092 | 0.038 | 0.690 | 0.472 |  | 0 |  | 0.043 |
| eccentricity | agreement | text_only | 12 | ok | 0.762 | 0.670 | 0.840 | tied | -0.020 | -0.058 | 0.014 | 0.692 | 0.493 |  | 0 |  | 0.000 |
| eig_val_laplacian | agreement | text_only | 12 | ok | 0.782 | 0.694 | 0.857 | best | 0.000 | 0.000 | 0.000 | 0.689 | 0.511 |  | 0 |  | 0.000 |
| num_semantic_sets | agreement | text_only | 12 | ok | 0.763 | 0.668 | 0.846 | tied | -0.018 | -0.085 | 0.043 | 0.683 | 0.486 |  | 0 |  | 0.000 |
| semantic_entropy | agreement | logprobs | 12 | ok | 0.745 | 0.644 | 0.833 | tied | -0.037 | -0.103 | 0.032 | 0.693 | 0.464 |  | 0 |  | 0.001 |
