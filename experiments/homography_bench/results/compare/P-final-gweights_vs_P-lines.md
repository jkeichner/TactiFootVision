# P-final-gweights against P-lines (valid, calib-valid)

## Headline (final)

| Number | base | candidate | difference [95%] | min effect | verdict |
|---|---|---|---|---|---|
| A2_auc5  | 0.885 | 0.885 | -0.000 [-0.000, 0.000] | 0.020 | neutral |
| A3_p90  | 1.140 | 1.141 | 0.000 [0.000, 0.001] | 0.243 | neutral |
| B1_acc@5_mean  | 0.669 | 0.669 | -0.000 [-0.000, 0.000] | 0.020 | neutral |
| jitter_p95 D1b | 0.032 | 0.033 | 0.000 [0.000, 0.001] | 0.006 | neutral |
| cost_gpu_p50 | – | – | | | not measured |

## Guardrails

| Guardrail | base | candidate | limit | holds |
|---|---|---|---|---|
| C1_availability | 0.9999486098977337 | 0.9999486098977337 | no more than 1 point below B0 | True |
| C1c_valid | 0.9995488097977837 | 0.9995488097977837 | no more than 1 point below B0 | True |
| D1_coverage | 0.9994229156648314 | 0.9994229156648314 | no more than 1 point below B0 | True |
| F1b_coverage | 0.999714029195624 | 0.999714029195624 | no more than 1 point below B0 | True |
| C2_gross | 0.0010278776695568299 | 0.0010278776695568299 | no more than 0.3 points above B0 | True |
| C3_beyond_horizon | 0.000399800099950025 | 0.000399800099950025 | at most 0.5% | True |
| D3_motion_p90 | 1.0353659390958616 | 1.0353659390958616 | at most 10% above B0 | True |
| A6_penalty_p90 | 1.0392472105265733 | 1.0394206230062344 | at most 10% above B0 | True |
| A6_far_p90 | 1.5338847634168025 | 1.5352602809587046 | at most 10% above B0 | True |
| F1_speed_mae | 0.9001704114796659 | 0.9002521058055256 | at most 5% above B0 | True |
| A9_iou | 0.9659419593743955 | 0.9658900396126084 | no more than 2 points below B0 | True |
| H1_worst_view@10 | 0.22248360422013116 | 0.22248360422013116 | no more than 2 points below B0 | True |
| F3_implausible_speed | 0.0053255536357098366 | 0.0053584013100944905 | no more than 0.1 point above B0 | True |
| C5_final | [0.0, 7.16] | [0.0, 7.16] | median within 0.5 s; worst pair not worse | True |
| C5_causal | [0.0, 7.16] | [0.0, 7.16] | median within 0.5 s; worst pair not worse | True |
| causal_track | [0.8841763532205045, 1.1427139229797747, 1.0485554916860256] | [0.8841763532205045, 1.1427139229797747, 1.0485554916860256] | AUC5 -0.01, p90 +5%, D3 +10% at most | True |
| cost_cpu | None | None | at most 1.25 x B0 | None |
| cost_gpu | None | None | at most 40 ms per frame, or B0's value when B0 misses 40 ms (same protocol) | None |
| vram | None | None | at most 6 GB | None |
| seeds | None | None | AUC5 spread over 3 seeds at most 0.005 | None |

## Causal + the baseline's smoother (shared track), candidate - B0

- A2_auc5: 0.000 [0.000, 0.000]
- A3_p90: 0.000 [0.000, 0.000]
- D1b_p95: 0.000 [0.000, 0.000]

## Verdict: beats_baseline = incomplete

- guardrails_hold: None
- rule_a: None
- rule_b: None
- guardrails_failed: []
- guardrails_not_measured: ['cost_cpu', 'cost_gpu', 'seeds', 'vram']

Missing (the verdict stays incomplete until these are measured):

- VRAM of P-final-gweights: no accepted cost_gpu.json
- cost cpu of P-final-gweights: not measured (run cost.py)
- cost gpu of P-final-gweights: not measured (run cost.py)
- seeds of P-final-gweights: not measured (run seeds.py)
