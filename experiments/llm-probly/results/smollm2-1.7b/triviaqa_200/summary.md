Run `smollm2-1.7b/triviaqa_200`, 200 questions, precision float32

| method | family | access | cost | status | auroc | ci_low | ci_high | vs_best | d_auroc | d_ci_low | d_ci_high | aurc | prr | ece | n_failed | coverage | seconds_per_question |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cocoa_msp | hybrid | logprobs | 12 | ok | 0.794 | 0.721 | 0.853 | tied | -0.023 | -0.088 | 0.048 | 0.444 | 0.613 |  | 0 |  | 0.000 |
| cocoa_p_true | hybrid | logprobs | 13 | ok | 0.789 | 0.715 | 0.848 | tied | -0.027 | -0.094 | 0.042 | 0.443 | 0.600 |  | 0 |  | 0.103 |
| deg_mat | agreement | text_only | 12 | ok | 0.785 | 0.714 | 0.845 | tied | -0.031 | -0.094 | 0.039 | 0.457 | 0.584 |  | 0 |  | 0.000 |
| discrete_semantic_entropy | agreement | text_only | 12 | ok | 0.783 | 0.713 | 0.841 | tied | -0.034 | -0.097 | 0.038 | 0.459 | 0.550 |  | 0 |  | 0.210 |
| dummy_random | baseline | text_only | 1 | ok | 0.525 | 0.440 | 0.612 | worse | -0.292 | -0.406 | -0.172 | 0.613 | 0.098 |  | 0 |  | 0.000 |
| eccentricity | agreement | text_only | 12 | ok | 0.788 | 0.717 | 0.848 | tied | -0.029 | -0.095 | 0.042 | 0.453 | 0.595 |  | 0 |  | 0.000 |
| eig_val_laplacian | agreement | text_only | 12 | ok | 0.776 | 0.701 | 0.837 | tied | -0.040 | -0.106 | 0.032 | 0.460 | 0.561 |  | 0 |  | 0.000 |
| greedy_cluster_share | agreement | text_only | 12 | ok | 0.763 | 0.688 | 0.825 | tied | -0.054 | -0.117 | 0.014 | 0.469 | 0.521 |  | 0 |  | 0.000 |
| largest_cluster_share | agreement | text_only | 12 | ok | 0.766 | 0.693 | 0.827 | tied | -0.051 | -0.118 | 0.020 | 0.465 | 0.535 |  | 0 |  | 0.000 |
| lexical_similarity | agreement | text_only | 11 | ok | 0.796 | 0.726 | 0.854 | tied | -0.020 | -0.077 | 0.047 | 0.445 | 0.585 |  | 0 |  | 0.000 |
| likelihood_mean | baseline | logprobs | 1 | ok | 0.809 | 0.738 | 0.871 | tied | -0.007 | -0.030 | 0.015 | 0.423 | 0.685 |  | 0 |  | 0.000 |
| mean_token_entropy | baseline | white_box | 1 | ok | 0.816 | 0.741 | 0.879 | best | 0.000 | 0.000 | 0.000 | 0.424 | 0.694 |  | 0 |  | 0.000 |
| msp | baseline | logprobs | 1 | ok | 0.795 | 0.726 | 0.855 | tied | -0.021 | -0.085 | 0.044 | 0.431 | 0.671 |  | 0 |  | 0.000 |
| num_semantic_sets | agreement | text_only | 12 | ok | 0.779 | 0.708 | 0.835 | tied | -0.037 | -0.105 | 0.034 | 0.462 | 0.540 |  | 0 |  | 0.000 |
| p_true_brainstorm | self_eval | logprobs | 12 | ok | 0.633 | 0.548 | 0.708 | worse | -0.183 | -0.276 | -0.092 | 0.550 | 0.346 | 0.366 | 0 | 0.986 | 0.217 |
| p_true_empirical | self_eval | text_only | 11 | ok | 0.589 | 0.511 | 0.666 | worse | -0.227 | -0.331 | -0.128 | 0.573 | 0.231 | 0.148 | 0 | 0.948 | 1.241 |
| p_true_zeroshot | self_eval | logprobs | 2 | ok | 0.606 | 0.520 | 0.687 | worse | -0.210 | -0.294 | -0.127 | 0.553 | 0.340 | 0.367 | 0 | 0.990 | 0.074 |
| semantic_entropy | agreement | logprobs | 12 | ok | 0.771 | 0.698 | 0.831 | tied | -0.045 | -0.114 | 0.027 | 0.459 | 0.539 |  | 0 |  | 0.000 |
| verbalized_2s | self_eval | text_only | 2 | ok | 0.507 | 0.473 | 0.544 | worse | -0.309 | -0.377 | -0.230 | 0.645 | -0.043 | 0.578 | 2 |  | 0.320 |
