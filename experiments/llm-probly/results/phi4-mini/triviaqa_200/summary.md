Run `phi4-mini/triviaqa_200`, 200 questions, precision float32

| method | family | access | cost | status | auroc | ci_low | ci_high | vs_best | d_auroc | d_ci_low | d_ci_high | aurc | prr | ece | n_failed | coverage | seconds_per_question |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cocoa_msp | hybrid | logprobs | 12 | ok | 0.837 | 0.780 | 0.889 | tied | -0.042 | -0.086 | 0.001 | 0.290 | 0.713 |  | 0 |  | 0.000 |
| cocoa_p_true | hybrid | logprobs | 13 | ok | 0.879 | 0.826 | 0.924 | best | 0.000 | 0.000 | 0.000 | 0.269 | 0.769 |  | 0 |  | 1.086 |
| deg_mat | agreement | text_only | 12 | ok | 0.850 | 0.794 | 0.899 | tied | -0.029 | -0.071 | 0.008 | 0.288 | 0.726 |  | 0 |  | 0.000 |
| discrete_semantic_entropy | agreement | text_only | 12 | ok | 0.848 | 0.790 | 0.898 | tied | -0.031 | -0.072 | 0.009 | 0.288 | 0.700 |  | 0 |  | 0.002 |
| dummy_random | baseline | text_only | 1 | ok | 0.496 | 0.416 | 0.580 | worse | -0.383 | -0.482 | -0.291 | 0.512 | 0.094 |  | 0 |  | 0.000 |
| eccentricity | agreement | text_only | 12 | ok | 0.825 | 0.765 | 0.881 | worse | -0.054 | -0.101 | -0.009 | 0.301 | 0.687 |  | 0 |  | 0.000 |
| eig_val_laplacian | agreement | text_only | 12 | ok | 0.854 | 0.798 | 0.904 | tied | -0.025 | -0.066 | 0.014 | 0.280 | 0.735 |  | 0 |  | 0.000 |
| greedy_cluster_share | agreement | text_only | 12 | ok | 0.852 | 0.794 | 0.903 | tied | -0.027 | -0.073 | 0.013 | 0.285 | 0.708 |  | 0 |  | 0.001 |
| largest_cluster_share | agreement | text_only | 12 | ok | 0.847 | 0.791 | 0.896 | tied | -0.032 | -0.073 | 0.009 | 0.288 | 0.700 |  | 0 |  | 0.001 |
| lexical_similarity | agreement | text_only | 11 | ok | 0.846 | 0.791 | 0.897 | tied | -0.033 | -0.074 | 0.007 | 0.286 | 0.725 |  | 0 |  | 0.000 |
| likelihood_mean | baseline | logprobs | 1 | ok | 0.846 | 0.791 | 0.897 | tied | -0.033 | -0.079 | 0.014 | 0.279 | 0.764 |  | 0 |  | 0.000 |
| mean_token_entropy | baseline | white_box | 1 | ok | 0.845 | 0.792 | 0.898 | tied | -0.034 | -0.086 | 0.017 | 0.276 | 0.766 |  | 0 |  | 0.000 |
| msp | baseline | logprobs | 1 | ok | 0.827 | 0.768 | 0.883 | tied | -0.053 | -0.106 | 0.003 | 0.291 | 0.735 |  | 0 |  | 0.000 |
| num_semantic_sets | agreement | text_only | 12 | ok | 0.843 | 0.783 | 0.893 | tied | -0.037 | -0.078 | 0.008 | 0.291 | 0.691 |  | 0 |  | 0.001 |
| p_true_brainstorm | self_eval | logprobs | 12 | ok | 0.877 | 0.828 | 0.924 | tied | -0.002 | -0.040 | 0.035 | 0.267 | 0.784 | 0.370 | 0 | 0.999 | 2.432 |
| p_true_zeroshot | self_eval | logprobs | 2 | ok | 0.841 | 0.785 | 0.895 | worse | -0.038 | -0.074 | -0.001 | 0.287 | 0.730 | 0.323 | 0 | 0.999 | 1.085 |
| semantic_entropy | agreement | logprobs | 12 | ok | 0.844 | 0.788 | 0.895 | tied | -0.035 | -0.079 | 0.005 | 0.288 | 0.697 |  | 0 |  | 0.001 |
