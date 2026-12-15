# P-lines against B0 (valid, calib-valid)

## Headline (final)

| Number | base | candidate | difference [95%] | min effect | verdict |
|---|---|---|---|---|---|
| A2_auc5  | 0.819 | 0.885 | 0.066 [0.045, 0.088] | 0.020 | improves |
| A3_p90  | 2.428 | 1.140 | -1.288 [-2.364, -0.514] | 0.243 | improves |
| B1_acc@5_mean  | 0.473 | 0.669 | 0.197 [0.171, 0.224] | 0.020 | improves |
| jitter_p95 D1b | 0.258 | 0.032 | -0.226 [-0.284, -0.169] | 0.052 | improves |
| cost_gpu_p50 | 84.553 | 6.072 | | | improves |

## Guardrails

| Guardrail | base | candidate | limit | holds |
|---|---|---|---|---|
| C1_availability | 0.9945071128714766 | 0.9999486098977337 | no more than 1 point below B0 | True |
| C1c_valid | 0.9864084653068586 | 0.9995488097977837 | no more than 1 point below B0 | True |
| D1_coverage | 0.9867560237277359 | 0.9994229156648314 | no more than 1 point below B0 | True |
| F1b_coverage | 0.9853900217246656 | 0.999714029195624 | no more than 1 point below B0 | True |
| C2_gross | 0.012367887493806837 | 0.0010278776695568299 | no more than 0.3 points above B0 | True |
| C3_beyond_horizon | 0.0032995328442685266 | 0.000399800099950025 | at most 0.5% | True |
| D3_motion_p90 | 3.924990189978725 | 1.0353659390958616 | at most 10% above B0 | True |
| A6_penalty_p90 | 2.4575366827705976 | 1.0392472105265733 | at most 10% above B0 | True |
| A6_far_p90 | 5.1513842305206206 | 1.5338847634168025 | at most 10% above B0 | True |
| F1_speed_mae | 1.6959640655768469 | 0.9001704114796659 | at most 5% above B0 | True |
| A9_iou | 0.9378119756414403 | 0.9659419593743955 | no more than 2 points below B0 | True |
| H1_worst_view@10 | 0.04576917593384659 | 0.22248360422013116 | no more than 2 points below B0 | True |
| F3_implausible_speed | 0.021096924975229685 | 0.0053255536357098366 | no more than 0.1 point above B0 | True |
| C5_final | [0.16, 9.8] | [0.0, 7.16] | median within 0.5 s; worst pair not worse | True |
| C5_causal | [0.0, 9.8] | [0.0, 7.16] | median within 0.5 s; worst pair not worse | True |
| causal_track | [0.817824791049502, 2.453683246805536, 3.8122819102221372] | [0.8841763532205045, 1.1427139229797747, 1.0485554916860256] | AUC5 -0.01, p90 +5%, D3 +10% at most | True |
| cost_cpu | 407.17209306028656 | 106.0635297126546 | at most 1.25 x B0 | True |
| cost_gpu | 84.55343957578947 | 6.07218946112232 | at most 84.6 ms per frame (gpu-v2) | True |
| vram | 0.4194304 | 0.228589568 | at most 6 GB | True |
| seeds | None | 0.0 | AUC5 spread over 3 seeds at most 0.005 | True |

## Causal + the baseline's smoother (shared track), candidate - B0

- A2_auc5: 0.065 [0.045, 0.087]
- A3_p90: -1.286 [-2.360, -0.511]
- D1b_p95: -0.205 [-0.267, -0.142]

## Verdict: beats_baseline = True

- guardrails_hold: True
- rule_a: True
- rule_b: True
- guardrails_failed: []
- guardrails_not_measured: []
