Run `ollama-qwen0.5b/triviaqa_200`, 200 questions, precision float32

| method | family | access | cost | status | auroc | ci_low | ci_high | vs_best | d_auroc | d_ci_low | d_ci_high | aurc | prr | ece | n_failed | coverage | seconds_per_question |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deg_mat | agreement | text_only | 12 | ok | 0.754 | 0.666 | 0.829 | tied | -0.005 | -0.054 | 0.040 | 0.714 | 0.458 |  | 0 |  | 0.000 |
| discrete_semantic_entropy | agreement | text_only | 12 | ok | 0.758 | 0.668 | 0.841 | tied | -0.001 | -0.020 | 0.020 | 0.712 | 0.469 |  | 0 |  | 6.014 |
| eccentricity | agreement | text_only | 12 | ok | 0.717 | 0.609 | 0.809 | tied | -0.041 | -0.118 | 0.021 | 0.722 | 0.444 |  | 0 |  | 0.000 |
| eig_val_laplacian | agreement | text_only | 12 | ok | 0.753 | 0.668 | 0.825 | tied | -0.005 | -0.058 | 0.047 | 0.718 | 0.437 |  | 0 |  | 0.000 |
| greedy_cluster_share | agreement | text_only | 12 | ok | 0.754 | 0.661 | 0.837 | tied | -0.005 | -0.064 | 0.053 | 0.716 | 0.420 |  | 0 |  | 0.001 |
| largest_cluster_share | agreement | text_only | 12 | ok | 0.759 | 0.668 | 0.841 | best | 0.000 | 0.000 | 0.000 | 0.710 | 0.470 |  | 0 |  | 0.001 |
| lexical_similarity | agreement | text_only | 11 | ok | 0.694 | 0.583 | 0.789 | tied | -0.064 | -0.148 | 0.010 | 0.742 | 0.395 |  | 0 |  | 0.001 |
| num_semantic_sets | agreement | text_only | 12 | ok | 0.753 | 0.664 | 0.834 | tied | -0.006 | -0.036 | 0.026 | 0.711 | 0.460 |  | 0 |  | 0.001 |
