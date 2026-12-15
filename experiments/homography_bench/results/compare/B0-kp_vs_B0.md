# B0-kp against B0 (valid, calib-valid)

## Headline (final)

| Number | base | candidate | difference [95%] | min effect | verdict |
|---|---|---|---|---|---|
| A2_auc5  | 0.819 | 0.675 | -0.144 [-0.173, -0.116] | 0.020 | worse |
| A3_p90  | 2.428 | 4.695 | 2.267 [1.051, 3.344] | 0.243 | worse |
| B1_acc@5_mean  | 0.473 | 0.231 | -0.242 [-0.268, -0.218] | 0.020 | worse |
| jitter_p95 D1b | 0.267 | 0.620 | 0.353 [0.233, 0.486] | 0.053 | worse |
| cost_gpu_p50 | 84.553 | 11.804 | | | improves |

## Guardrails

| Guardrail | base | candidate | limit | holds |
|---|---|---|---|---|
| C1_availability | 0.9945071128714766 | 0.9945071128714766 | no more than 1 point below B0 | True |
| C1c_valid | 0.9864084653068586 | 0.9384734027901783 | no more than 1 point below B0 | False |
| D1_coverage | 0.9867560237277359 | 0.935217453742766 | no more than 1 point below B0 | False |
| F1b_coverage | 0.9853900217246656 | 0.9284823503987042 | no more than 1 point below B0 | False |
| C2_gross | 0.012367887493806837 | 0.008051414045166102 | no more than 0.3 points above B0 | True |
| C3_beyond_horizon | 0.0032995328442685266 | 0.023005869036745213 | at most 0.5% | False |
| D3_motion_p90 | 3.924990189978725 | 5.148625347126214 | at most 10% above B0 | False |
| A6_penalty_p90 | 2.4575366827705976 | 2.2661338999049985 | at most 10% above B0 | True |
| A6_far_p90 | 5.1513842305206206 | 6.151840406984346 | at most 10% above B0 | False |
| F1_speed_mae | 1.6959640655768469 | 2.985293614222862 | at most 5% above B0 | False |
| A9_iou | 0.9378119756414403 | 0.8724293459506581 | no more than 2 points below B0 | False |
| H1_worst_view@10 | 0.04576917593384659 | 0.015203035487466626 | no more than 2 points below B0 | False |
| F3_implausible_speed | 0.021096924975229685 | 0.04429048681450444 | no more than 0.1 point above B0 | False |
| C5_final | [0.16, 9.8] | [0.16, 10.2] | median within 0.5 s; worst pair not worse | False |
| C5_causal | [0.0, 9.8] | [0.0, 10.2] | median within 0.5 s; worst pair not worse | False |
| causal_track | [0.817824791049502, 2.453683246805536, 3.8122819102221372] | [0.6775207940592115, 4.579842510746239, 4.986491418514041] | AUC5 -0.01, p90 +5%, D3 +10% at most | False |
| cost_cpu | 407.17209306028656 | 336.89219207239046 | at most 1.25 x B0 | True |
| cost_gpu | 84.55343957578947 | 11.803827179336984 | at most 84.6 ms per frame (gpu-v2) | True |
| vram | 0.4194304 | 0.4194304 | at most 6 GB | True |
| seeds | None | 0.0 | AUC5 spread over 3 seeds at most 0.005 | True |

## Causal + the baseline's smoother (shared track), candidate - B0

- A2_auc5: -0.144 [-0.173, -0.116]
- A3_p90: 2.267 [1.051, 3.344]
- D1b_p95: 0.358 [0.237, 0.494]

## Verdict: beats_baseline = False

- guardrails_hold: False
- rule_a: False
- rule_b: False
- guardrails_failed: ['A6_far_p90', 'A9_iou', 'C1c_valid', 'C3_beyond_horizon', 'C5_causal', 'C5_final', 'D1_coverage', 'D3_motion_p90', 'F1_speed_mae', 'F1b_coverage', 'F3_implausible_speed', 'H1_worst_view@10', 'causal_track']
- guardrails_not_measured: []
