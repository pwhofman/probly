Run `qwen3-1.7b/triviaqa_200`, 200 questions, precision float32

| method | family | access | cost | status | auroc | ci_low | ci_high | vs_best | d_auroc | d_ci_low | d_ci_high | aurc | prr | ece | n_failed | coverage | seconds_per_question |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cocoa_msp | hybrid | logprobs | 12 | ok | 0.779 | 0.712 | 0.848 | tied | -0.066 | -0.150 | 0.018 | 0.600 | 0.467 |  | 0 |  | 0.000 |
| cocoa_p_true | hybrid | logprobs | 13 | ok | 0.832 | 0.769 | 0.895 | tied | -0.013 | -0.065 | 0.041 | 0.572 | 0.542 |  | 0 |  | 0.497 |
| deg_mat | agreement | text_only | 12 | ok | 0.770 | 0.697 | 0.842 | tied | -0.074 | -0.163 | 0.014 | 0.601 | 0.461 |  | 0 |  | 0.000 |
| discrete_semantic_entropy | agreement | text_only | 12 | ok | 0.765 | 0.692 | 0.832 | tied | -0.080 | -0.167 | 0.005 | 0.609 | 0.435 |  | 0 |  | 0.010 |
| dummy_random | baseline | text_only | 1 | ok | 0.542 | 0.436 | 0.641 | worse | -0.303 | -0.421 | -0.200 | 0.711 | 0.223 |  | 0 |  | 0.000 |
| eccentricity | agreement | text_only | 12 | ok | 0.784 | 0.713 | 0.853 | tied | -0.060 | -0.148 | 0.028 | 0.595 | 0.480 |  | 0 |  | 0.000 |
| eig_val_laplacian | agreement | text_only | 12 | ok | 0.779 | 0.709 | 0.845 | tied | -0.066 | -0.153 | 0.022 | 0.597 | 0.466 |  | 0 |  | 0.000 |
| greedy_cluster_share | agreement | text_only | 12 | ok | 0.758 | 0.686 | 0.828 | tied | -0.086 | -0.175 | 0.001 | 0.612 | 0.427 |  | 0 |  | 0.001 |
| largest_cluster_share | agreement | text_only | 12 | ok | 0.753 | 0.679 | 0.823 | worse | -0.092 | -0.184 | -0.002 | 0.615 | 0.423 |  | 0 |  | 0.001 |
| lexical_similarity | agreement | text_only | 11 | ok | 0.775 | 0.706 | 0.845 | tied | -0.069 | -0.154 | 0.016 | 0.603 | 0.471 |  | 0 |  | 0.000 |
| likelihood_mean | baseline | logprobs | 1 | ok | 0.757 | 0.676 | 0.835 | worse | -0.088 | -0.170 | -0.006 | 0.609 | 0.555 |  | 0 |  | 0.000 |
| mean_token_entropy | baseline | white_box | 1 | ok | 0.763 | 0.683 | 0.842 | tied | -0.081 | -0.167 | 0.005 | 0.594 | 0.566 |  | 0 |  | 0.000 |
| msp | baseline | logprobs | 1 | ok | 0.794 | 0.730 | 0.859 | tied | -0.050 | -0.126 | 0.027 | 0.590 | 0.592 |  | 0 |  | 0.000 |
| num_semantic_sets | agreement | text_only | 12 | ok | 0.775 | 0.704 | 0.840 | tied | -0.069 | -0.153 | 0.017 | 0.605 | 0.447 |  | 0 |  | 0.001 |
| p_true_brainstorm | self_eval | logprobs | 12 | ok | 0.799 | 0.718 | 0.867 | tied | -0.045 | -0.110 | 0.018 | 0.577 | 0.616 | 0.741 | 0 | 1.000 | 1.148 |
| p_true_zeroshot | self_eval | logprobs | 2 | ok | 0.845 | 0.780 | 0.902 | best | 0.000 | 0.000 | 0.000 | 0.555 | 0.618 | 0.725 | 0 | 1.000 | 0.498 |
| semantic_entropy | agreement | logprobs | 12 | ok | 0.753 | 0.679 | 0.824 | worse | -0.091 | -0.181 | -0.003 | 0.614 | 0.423 |  | 0 |  | 0.001 |
