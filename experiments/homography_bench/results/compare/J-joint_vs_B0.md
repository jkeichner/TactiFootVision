# J-joint against B0 (valid, calib-valid)

## Headline (final)

| Number | base | candidate | difference [95%] | min effect | verdict |
|---|---|---|---|---|---|
| A2_auc5  | 0.819 | 0.883 | 0.064 [0.043, 0.086] | 0.020 | improves |
| A3_p90  | 2.428 | 1.162 | -1.267 [-2.330, -0.510] | 0.243 | improves |
| B1_acc@5_mean  | 0.473 | 0.665 | 0.192 [0.168, 0.218] | 0.020 | improves |
| jitter_p95 D1b | 0.258 | 0.080 | -0.177 [-0.235, -0.121] | 0.052 | improves |
| cost_gpu_p50 | – | – | | | not measured |

## Guardrails

| Guardrail | base | candidate | limit | holds |
|---|---|---|---|---|
| C1_availability | 0.9945071128714766 | 1.0 | no more than 1 point below B0 | True |
| C1c_valid | 0.9864084653068586 | 0.999800099950025 | no more than 1 point below B0 | True |
| D1_coverage | 0.9867560237277359 | 0.999600124636477 | no more than 1 point below B0 | True |
| F1b_coverage | 0.9853900217246656 | 0.9999135437103049 | no more than 1 point below B0 | True |
| C2_gross | 0.012367887493806837 | 0.0015955622505990196 | no more than 0.3 points above B0 | True |
| C3_beyond_horizon | 0.0032995328442685266 | 0.0001999000499750125 | at most 0.5% | True |
| D3_motion_p90 | 3.924990189978725 | 1.1203755289568653 | at most 10% above B0 | True |
| A6_penalty_p90 | 2.4575366827705976 | 1.0349561758176018 | at most 10% above B0 | True |
| A6_far_p90 | 5.1513842305206206 | 1.5476526536580428 | at most 10% above B0 | True |
| F1_speed_mae | 1.6959640655768469 | 1.0005349571501005 | at most 5% above B0 | True |
| A9_iou | 0.9378119756414403 | 0.9653761450299103 | no more than 2 points below B0 | True |
| H1_worst_view@10 | 0.04576917593384659 | 0.19747453145656738 | no more than 2 points below B0 | True |
| F3_implausible_speed | 0.021096924975229685 | 0.006875900620619342 | no more than 0.1 point above B0 | True |
| C5_final | [0.16, 9.8] | [0.16, 7.24] | median within 0.5 s; worst pair not worse | True |
| C5_causal | [0.0, 9.8] | [0.0, 7.16] | median within 0.5 s; worst pair not worse | True |
| causal_track | [0.817824791049502, 2.453683246805536, 3.8122819102221372] | [0.8830256515524556, 1.1587593478945544, 1.105189768081244] | AUC5 -0.01, p90 +5%, D3 +10% at most | True |
| cost_cpu | None | None | at most 1.25 x B0 | None |
| cost_gpu | None | None | at most 96.4 ms per frame | None |
| vram | None | None | at most 6 GB | None |
| seeds | None | None | AUC5 spread over 3 seeds at most 0.005 | None |

## Causal + the baseline's smoother (shared track), candidate - B0

- A2_auc5: 0.064 [0.043, 0.086]
- A3_p90: -1.267 [-2.330, -0.510]
- D1b_p95: -0.169 [-0.233, -0.106]

## Verdict: beats_baseline = incomplete

- guardrails_hold: None
- rule_a: None
- rule_b: None
- guardrails_failed: []
- guardrails_not_measured: ['cost_cpu', 'cost_gpu', 'seeds', 'vram']

Missing (the verdict stays incomplete until these are measured):

- VRAM of J-joint: no accepted cost_gpu.json
- cost cpu of J-joint: not measured (run cost.py)
- cost gpu of J-joint: not measured (run cost.py)
- seeds of J-joint: not measured (run seeds.py)
