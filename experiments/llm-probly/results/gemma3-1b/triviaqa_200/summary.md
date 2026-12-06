Run `gemma3-1b/triviaqa_200`, 200 questions, precision float32

| method | family | access | cost | status | auroc | ci_low | ci_high | vs_best | d_auroc | d_ci_low | d_ci_high | aurc | prr | ece | n_failed | coverage | seconds_per_question |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cocoa_msp | hybrid | logprobs | 12 | ok | 0.763 | 0.692 | 0.831 | tied | -0.007 | -0.038 | 0.022 | 0.592 | 0.456 |  | 0 |  | 0.000 |
| cocoa_p_true | hybrid | logprobs | 13 | ok | 0.752 | 0.669 | 0.826 | tied | -0.019 | -0.082 | 0.041 | 0.590 | 0.462 |  | 0 |  | 0.753 |
| deg_mat | agreement | text_only | 12 | ok | 0.768 | 0.698 | 0.832 | tied | -0.003 | -0.052 | 0.040 | 0.589 | 0.462 |  | 0 |  | 0.000 |
| discrete_semantic_entropy | agreement | text_only | 12 | ok | 0.740 | 0.669 | 0.805 | tied | -0.030 | -0.085 | 0.023 | 0.606 | 0.366 |  | 0 |  | 0.002 |
| dummy_random | baseline | text_only | 1 | ok | 0.522 | 0.433 | 0.608 | worse | -0.248 | -0.358 | -0.136 | 0.717 | 0.122 |  | 0 |  | 0.000 |
| eccentricity | agreement | text_only | 12 | ok | 0.768 | 0.700 | 0.837 | tied | -0.002 | -0.053 | 0.041 | 0.584 | 0.459 |  | 0 |  | 0.000 |
| eig_val_laplacian | agreement | text_only | 12 | ok | 0.760 | 0.686 | 0.829 | tied | -0.010 | -0.065 | 0.039 | 0.590 | 0.458 |  | 0 |  | 0.000 |
| greedy_cluster_share | agreement | text_only | 12 | ok | 0.735 | 0.661 | 0.804 | tied | -0.035 | -0.093 | 0.020 | 0.605 | 0.364 |  | 0 |  | 0.001 |
| largest_cluster_share | agreement | text_only | 12 | ok | 0.742 | 0.671 | 0.807 | tied | -0.028 | -0.080 | 0.024 | 0.603 | 0.368 |  | 0 |  | 0.001 |
| lexical_similarity | agreement | text_only | 11 | ok | 0.758 | 0.687 | 0.829 | tied | -0.012 | -0.061 | 0.033 | 0.586 | 0.430 |  | 0 |  | 0.000 |
| likelihood_mean | baseline | logprobs | 1 | ok | 0.742 | 0.668 | 0.814 | tied | -0.028 | -0.065 | 0.010 | 0.598 | 0.464 |  | 0 |  | 0.000 |
| mean_token_entropy | baseline | white_box | 1 | ok | 0.746 | 0.671 | 0.820 | tied | -0.024 | -0.069 | 0.018 | 0.596 | 0.467 |  | 0 |  | 0.000 |
| msp | baseline | logprobs | 1 | ok | 0.770 | 0.701 | 0.842 | best | 0.000 | 0.000 | 0.000 | 0.581 | 0.503 |  | 0 |  | 0.000 |
| num_semantic_sets | agreement | text_only | 12 | ok | 0.731 | 0.653 | 0.801 | tied | -0.039 | -0.101 | 0.018 | 0.607 | 0.357 |  | 0 |  | 0.001 |
| p_true_brainstorm | self_eval | logprobs | 12 | ok | 0.555 | 0.468 | 0.640 | worse | -0.215 | -0.308 | -0.119 | 0.704 | 0.117 | 0.618 | 0 | 0.990 | 1.058 |
| p_true_zeroshot | self_eval | logprobs | 2 | ok | 0.671 | 0.592 | 0.753 | worse | -0.099 | -0.188 | -0.016 | 0.634 | 0.347 | 0.694 | 0 | 0.994 | 0.628 |
| semantic_entropy | agreement | logprobs | 12 | ok | 0.743 | 0.671 | 0.809 | tied | -0.027 | -0.081 | 0.023 | 0.602 | 0.372 |  | 0 |  | 0.001 |
