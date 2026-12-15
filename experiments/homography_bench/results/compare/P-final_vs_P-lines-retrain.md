# P-final against P-lines-retrain (valid, calib-valid)

## Headline (final)

| Number | base | candidate | difference [95%] | min effect | verdict |
|---|---|---|---|---|---|
| A2_auc5  | 0.886 | 0.886 | 0.000 [0.000, 0.000] | 0.020 | neutral |
| A3_p90  | 1.139 | 1.139 | 0.000 [0.000, 0.000] | 0.243 | neutral |
| B1_acc@5_mean  | 0.670 | 0.670 | 0.000 [0.000, 0.000] | 0.020 | neutral |
| jitter_p95 D1b | 0.033 | 0.033 | 0.000 [0.000, 0.001] | 0.007 | neutral |
| cost_gpu_p50 | – | – | | | not measured |

## Guardrails

| Guardrail | base | candidate | limit | holds |
|---|---|---|---|---|
| C1_availability | 0.9999025099530536 | 0.9999025099530536 | no more than 1 point below B0 | True |
| C1c_valid | 0.9998025599280661 | 0.9998025599280661 | no more than 1 point below B0 | True |
| D1_coverage | 0.9996755378477159 | 0.9996755378477159 | no more than 1 point below B0 | True |
| F1b_coverage | 0.9998548786565361 | 0.9998548786565361 | no more than 1 point below B0 | True |
| C2_gross | 0.0007446276861569216 | 0.0007446276861569216 | no more than 0.3 points above B0 | True |
| C3_beyond_horizon | 9.995002498750625e-05 | 9.995002498750625e-05 | at most 0.5% | True |
| D3_motion_p90 | 1.0394686176727423 | 1.0394686176727423 | at most 10% above B0 | True |
| A6_penalty_p90 | 1.040870388655618 | 1.0408694267182284 | at most 10% above B0 | True |
| A6_far_p90 | 1.5408128993652308 | 1.5408178556468135 | at most 10% above B0 | True |
| F1_speed_mae | 0.911004957656017 | 0.9108906831975536 | at most 5% above B0 | True |
| A9_iou | 0.9664408908202909 | 0.9664417755895205 | no more than 2 points below B0 | True |
| H1_worst_view@10 | 0.22787995437696035 | 0.22787995437696035 | no more than 2 points below B0 | True |
| F3_implausible_speed | 0.005053036838167303 | 0.005053036838167303 | no more than 0.1 point above B0 | True |
| C5_final | [0.0, 7.16] | [0.0, 7.16] | median within 0.5 s; worst pair not worse | True |
| C5_causal | [0.0, 7.16] | [0.0, 7.16] | median within 0.5 s; worst pair not worse | True |
| causal_track | [0.885035234156542, 1.1422735020113683, 1.0478482268276466] | [0.885035234156542, 1.1422735020113683, 1.0478482268276466] | AUC5 -0.01, p90 +5%, D3 +10% at most | True |
| cost_cpu | None | None | at most 1.25 x B0 | None |
| cost_gpu | None | None | at most 40 ms per frame, or B0's value when B0 misses 40 ms (same protocol) | None |
| vram | None | None | at most 6 GB | None |
| seeds | None | 0.0 | AUC5 spread over 3 seeds at most 0.005 | True |

## Causal + the baseline's smoother (shared track), candidate - B0

- A2_auc5: 0.000 [0.000, 0.000]
- A3_p90: 0.000 [0.000, 0.000]
- D1b_p95: 0.000 [0.000, 0.000]

## Verdict: beats_baseline = incomplete

- guardrails_hold: None
- rule_a: None
- rule_b: None
- guardrails_failed: []
- guardrails_not_measured: ['cost_cpu', 'cost_gpu', 'vram']

Missing (the verdict stays incomplete until these are measured):

- VRAM of P-final: no accepted cost_gpu.json
- cost cpu of P-final: not measured (run cost.py)
- cost cpu of P-lines-retrain: not measured (run cost.py)
- cost gpu of P-final: not measured (run cost.py)
- cost gpu of P-lines-retrain: not measured (run cost.py)
