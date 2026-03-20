# Active Learning Report

## Entropy Strategy
|   iteration |   n_labeled | strategy   |   accuracy |   f1_macro |
|------------:|------------:|:-----------|-----------:|-----------:|
|           0 |          50 | entropy    |     0.4955 |     0.4722 |
|           1 |          70 | entropy    |     0.3484 |     0.2725 |
|           2 |          90 | entropy    |     0.4916 |     0.4471 |
|           3 |         110 | entropy    |     0.5742 |     0.5628 |
|           4 |         130 | entropy    |     0.5923 |     0.584  |
|           5 |         150 | entropy    |     0.6219 |     0.6153 |

## Random Baseline
|   iteration |   n_labeled | strategy   |   accuracy |   f1_macro |
|------------:|------------:|:-----------|-----------:|-----------:|
|           0 |          50 | random     |     0.4955 |     0.4722 |
|           1 |          70 | random     |     0.3265 |     0.253  |
|           2 |          90 | random     |     0.3019 |     0.2068 |
|           3 |         110 | random     |     0.3587 |     0.2869 |
|           4 |         130 | random     |     0.3987 |     0.3316 |
|           5 |         150 | random     |     0.4271 |     0.3678 |

## Savings
- **target_score**: 0.4271
- **n_active**: 50
- **n_random**: 150
- **saved**: 100
- **saved_pct**: 66.7
