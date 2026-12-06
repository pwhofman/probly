Run `qwen1.5b/triviaqa_200_gen-rp1-k0-p1`, 200 questions, precision float32

| method | family | access | cost | status | auroc | ci_low | ci_high | vs_best | d_auroc | d_ci_low | d_ci_high | aurc | prr | ece | n_failed | coverage | seconds_per_question |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cocoa_msp | hybrid | logprobs | 12 | ok | 0.775 | 0.702 | 0.834 | worse | -0.059 | -0.118 | -0.002 | 0.442 | 0.579 |  | 0 |  | 0.000 |
| cocoa_p_true | hybrid | logprobs | 13 | ok | 0.834 | 0.772 | 0.886 | best | 0.000 | 0.000 | 0.000 | 0.391 | 0.688 |  | 0 |  | 0.473 |
| deg_mat | agreement | text_only | 12 | ok | 0.797 | 0.730 | 0.852 | tied | -0.037 | -0.091 | 0.012 | 0.422 | 0.582 |  | 0 |  | 0.000 |
| discrete_semantic_entropy | agreement | text_only | 12 | ok | 0.801 | 0.739 | 0.855 | tied | -0.033 | -0.081 | 0.013 | 0.426 | 0.588 |  | 0 |  | 1.983 |
| dummy_random | baseline | text_only | 1 | ok | 0.522 | 0.438 | 0.607 | worse | -0.312 | -0.408 | -0.212 | 0.591 | 0.133 |  | 0 |  | 0.000 |
| eccentricity | agreement | text_only | 12 | ok | 0.770 | 0.701 | 0.832 | worse | -0.063 | -0.124 | -0.008 | 0.441 | 0.541 |  | 0 |  | 0.000 |
| eig_val_laplacian | agreement | text_only | 12 | ok | 0.795 | 0.731 | 0.852 | tied | -0.039 | -0.092 | 0.011 | 0.431 | 0.578 |  | 0 |  | 0.000 |
| greedy_cluster_share | agreement | text_only | 12 | ok | 0.789 | 0.725 | 0.846 | worse | -0.045 | -0.093 | -0.001 | 0.429 | 0.574 |  | 0 |  | 0.001 |
| largest_cluster_share | agreement | text_only | 12 | ok | 0.799 | 0.736 | 0.854 | tied | -0.035 | -0.086 | 0.012 | 0.425 | 0.586 |  | 0 |  | 0.001 |
| lexical_similarity | agreement | text_only | 11 | ok | 0.762 | 0.689 | 0.826 | worse | -0.072 | -0.128 | -0.017 | 0.443 | 0.539 |  | 0 |  | 0.000 |
| likelihood_mean | baseline | logprobs | 1 | ok | 0.787 | 0.721 | 0.845 | tied | -0.047 | -0.109 | 0.009 | 0.427 | 0.628 |  | 0 |  | 0.000 |
| mean_token_entropy | baseline | white_box | 1 | ok | 0.795 | 0.728 | 0.852 | tied | -0.039 | -0.099 | 0.018 | 0.419 | 0.650 |  | 0 |  | 0.000 |
| msp | baseline | logprobs | 1 | ok | 0.747 | 0.671 | 0.815 | worse | -0.087 | -0.160 | -0.018 | 0.450 | 0.565 |  | 0 |  | 0.000 |
| num_semantic_sets | agreement | text_only | 12 | ok | 0.795 | 0.733 | 0.850 | tied | -0.039 | -0.090 | 0.010 | 0.428 | 0.576 |  | 0 |  | 0.001 |
| p_true_brainstorm | self_eval | logprobs | 12 | ok | 0.826 | 0.767 | 0.876 | tied | -0.008 | -0.058 | 0.040 | 0.406 | 0.662 | 0.368 | 0 | 0.999 | 1.242 |
| p_true_zeroshot | self_eval | logprobs | 2 | ok | 0.802 | 0.738 | 0.857 | tied | -0.032 | -0.073 | 0.011 | 0.419 | 0.613 | 0.336 | 0 | 1.000 | 0.481 |
| semantic_entropy | agreement | logprobs | 12 | ok | 0.801 | 0.738 | 0.854 | tied | -0.033 | -0.085 | 0.016 | 0.424 | 0.586 |  | 0 |  | 0.001 |
