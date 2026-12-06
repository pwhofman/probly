Run `llama3.2-1b/triviaqa_200`, 200 questions, precision float32

| method | family | access | cost | status | auroc | ci_low | ci_high | vs_best | d_auroc | d_ci_low | d_ci_high | aurc | prr | ece | n_failed | coverage | seconds_per_question |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cocoa_msp | hybrid | logprobs | 12 | ok | 0.743 | 0.665 | 0.816 | worse | -0.064 | -0.125 | -0.008 | 0.500 | 0.510 |  | 0 |  | 0.000 |
| cocoa_p_true | hybrid | logprobs | 13 | ok | 0.755 | 0.677 | 0.830 | tied | -0.052 | -0.124 | 0.015 | 0.487 | 0.536 |  | 0 |  | 0.650 |
| deg_mat | agreement | text_only | 12 | ok | 0.757 | 0.681 | 0.831 | tied | -0.049 | -0.105 | 0.006 | 0.495 | 0.524 |  | 0 |  | 0.000 |
| discrete_semantic_entropy | agreement | text_only | 12 | ok | 0.759 | 0.685 | 0.829 | tied | -0.047 | -0.105 | 0.005 | 0.496 | 0.553 |  | 0 |  | 0.002 |
| dummy_random | baseline | text_only | 1 | ok | 0.581 | 0.488 | 0.669 | worse | -0.225 | -0.339 | -0.116 | 0.600 | 0.259 |  | 0 |  | 0.000 |
| eccentricity | agreement | text_only | 12 | ok | 0.765 | 0.689 | 0.837 | tied | -0.042 | -0.098 | 0.013 | 0.486 | 0.528 |  | 0 |  | 0.000 |
| eig_val_laplacian | agreement | text_only | 12 | ok | 0.747 | 0.671 | 0.820 | worse | -0.060 | -0.116 | -0.004 | 0.496 | 0.509 |  | 0 |  | 0.000 |
| greedy_cluster_share | agreement | text_only | 12 | ok | 0.759 | 0.689 | 0.825 | tied | -0.048 | -0.108 | 0.006 | 0.495 | 0.553 |  | 0 |  | 0.002 |
| largest_cluster_share | agreement | text_only | 12 | ok | 0.760 | 0.686 | 0.831 | tied | -0.047 | -0.106 | 0.008 | 0.493 | 0.553 |  | 0 |  | 0.002 |
| lexical_similarity | agreement | text_only | 11 | ok | 0.781 | 0.709 | 0.852 | tied | -0.026 | -0.080 | 0.022 | 0.477 | 0.583 |  | 0 |  | 0.000 |
| likelihood_mean | baseline | logprobs | 1 | ok | 0.798 | 0.730 | 0.863 | tied | -0.009 | -0.033 | 0.012 | 0.474 | 0.631 |  | 0 |  | 0.000 |
| mean_token_entropy | baseline | white_box | 1 | ok | 0.807 | 0.739 | 0.870 | best | 0.000 | 0.000 | 0.000 | 0.471 | 0.646 |  | 0 |  | 0.000 |
| msp | baseline | logprobs | 1 | ok | 0.730 | 0.654 | 0.803 | worse | -0.077 | -0.140 | -0.017 | 0.511 | 0.550 |  | 0 |  | 0.000 |
| num_semantic_sets | agreement | text_only | 12 | ok | 0.754 | 0.679 | 0.824 | worse | -0.053 | -0.112 | -0.000 | 0.497 | 0.546 |  | 0 |  | 0.001 |
| p_true_brainstorm | self_eval | logprobs | 12 | ok | 0.550 | 0.463 | 0.635 | worse | -0.256 | -0.374 | -0.138 | 0.621 | 0.161 | 0.097 | 0 | 0.994 | 1.619 |
| p_true_zeroshot | self_eval | logprobs | 2 | ok | 0.555 | 0.472 | 0.637 | worse | -0.251 | -0.364 | -0.127 | 0.630 | 0.186 | 0.096 | 0 | 0.997 | 0.644 |
| semantic_entropy | agreement | logprobs | 12 | ok | 0.764 | 0.692 | 0.833 | tied | -0.043 | -0.097 | 0.010 | 0.491 | 0.557 |  | 0 |  | 0.002 |
