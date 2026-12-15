# P-final against B0 (valid, calib-valid)

## Headline (final)

| Number | base | candidate | difference [95%] | min effect | verdict |
|---|---|---|---|---|---|
| A2_auc5  | 0.819 | 0.886 | 0.067 [0.046, 0.089] | 0.020 | improves |
| A3_p90  | 2.428 | 1.139 | -1.289 [-2.368, -0.513] | 0.243 | improves |
| B1_acc@5_mean  | 0.473 | 0.670 | 0.197 [0.171, 0.224] | 0.020 | improves |
| jitter_p95 D1b | 0.261 | 0.033 | -0.228 [-0.286, -0.171] | 0.052 | improves |
| cost_gpu_p50 | 84.553 | 6.159 | | | improves |

## Guardrails

| Guardrail | base | candidate | limit | holds |
|---|---|---|---|---|
| C1_availability | 0.9945071128714766 | 0.9999025099530536 | no more than 1 point below B0 | True |
| C1c_valid | 0.9864084653068586 | 0.9998025599280661 | no more than 1 point below B0 | True |
| D1_coverage | 0.9867560237277359 | 0.9996755378477159 | no more than 1 point below B0 | True |
| F1b_coverage | 0.9853900217246656 | 0.9998548786565361 | no more than 1 point below B0 | True |
| C2_gross | 0.012367887493806837 | 0.0007446276861569216 | no more than 0.3 points above B0 | True |
| C3_beyond_horizon | 0.0032995328442685266 | 9.995002498750625e-05 | at most 0.5% | True |
| D3_motion_p90 | 3.924990189978725 | 1.0394686176727423 | at most 10% above B0 | True |
| A6_penalty_p90 | 2.4575366827705976 | 1.0408694267182284 | at most 10% above B0 | True |
| A6_far_p90 | 5.1513842305206206 | 1.5408178556468135 | at most 10% above B0 | True |
| F1_speed_mae | 1.6959640655768469 | 0.9108906831975536 | at most 5% above B0 | True |
| A9_iou | 0.9378119756414403 | 0.9664417755895205 | no more than 2 points below B0 | True |
| H1_worst_view@10 | 0.04576917593384659 | 0.22787995437696035 | no more than 2 points below B0 | True |
| F3_implausible_speed | 0.021096924975229685 | 0.005053036838167303 | no more than 0.1 point above B0 | True |
| C5_final | [0.16, 9.8] | [0.0, 7.16] | median within 0.5 s; worst pair not worse | True |
| C5_causal | [0.0, 9.8] | [0.0, 7.16] | median within 0.5 s; worst pair not worse | True |
| causal_track | [0.817824791049502, 2.453683246805536, 3.8122819102221372] | [0.885035234156542, 1.1422735020113683, 1.0478482268276466] | AUC5 -0.01, p90 +5%, D3 +10% at most | True |
| cost_cpu | 407.17209306028656 | 119.36272137080334 | at most 1.25 x B0 | True |
| cost_gpu | 84.55343957578947 | 6.158514451103084 | at most 84.6 ms per frame (gpu-v2) | True |
| vram | 0.4194304 | 0.228589568 | at most 6 GB | True |
| seeds | None | 0.0 | AUC5 spread over 3 seeds at most 0.005 | True |

## Causal + the baseline's smoother (shared track), candidate - B0

- A2_auc5: 0.066 [0.045, 0.088]
- A3_p90: -1.287 [-2.363, -0.512]
- D1b_p95: -0.212 [-0.272, -0.155]

## Verdict: beats_baseline = True

- guardrails_hold: True
- rule_a: True
- rule_b: True
- guardrails_failed: []
- guardrails_not_measured: []
