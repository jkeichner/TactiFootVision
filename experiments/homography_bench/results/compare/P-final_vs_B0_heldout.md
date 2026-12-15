# P-final against B0 (test, calib-test)

## Headline (final)

| Number | base | candidate | difference [95%] | min effect | verdict |
|---|---|---|---|---|---|
| A2_auc5  | 0.830 | 0.898 | 0.068 [0.039, 0.107] | 0.020 | improves |
| A3_p90  | 2.921 | 1.102 | -1.820 [-2.891, -0.896] | 0.243 | improves |
| B1_acc@5_mean  | 0.485 | 0.642 | 0.157 [0.138, 0.182] | 0.020 | improves |
| jitter_p95 D1b | 0.185 | 0.039 | -0.147 [-0.285, -0.069] | 0.037 | improves |
| cost_gpu_p50 | 84.553 | 6.159 | | | improves |

## Guardrails

| Guardrail | base | candidate | limit | holds |
|---|---|---|---|---|
| C1_availability | 0.9946445982751739 | 0.9985638926165256 | no more than 1 point below B0 | True |
| C1c_valid | 0.9495579572773194 | 0.9985638926165256 | no more than 1 point below B0 | True |
| D1_coverage | 0.949901985597308 | 0.9988636273703104 | no more than 1 point below B0 | True |
| F1b_coverage | 0.9443399924644894 | 0.9989519640053149 | no more than 1 point below B0 | True |
| C2_gross | 0.006988051881673681 | 0.0033374339767780095 | no more than 0.3 points above B0 | True |
| C3_beyond_horizon | 0.0063420661564433465 | 0.0 | at most 0.5% | True |
| D3_motion_p90 | 2.891388087892177 | 1.3392552243297997 | at most 10% above B0 | True |
| A6_penalty_p90 | 1.4128221537934358 | 0.9872688994714025 | at most 10% above B0 | True |
| A6_far_p90 | 3.3632127442687603 | 1.2143855781396722 | at most 10% above B0 | True |
| F1_speed_mae | 1.391402504147997 | 1.045215544467305 | at most 5% above B0 | True |
| A9_iou | 0.9094123894033419 | 0.9657906575181977 | no more than 2 points below B0 | True |
| H1_worst_view@10 | 0.05209571633531461 | 0.21528532144565143 | no more than 2 points below B0 | True |
| F3_implausible_speed | 0.012638446379008444 | 0.007604337932344487 | no more than 0.1 point above B0 | True |
| causal_track | [0.8303707904638439, 2.9212207369596364, 2.9308447576573604] | [0.896776649939592, 1.1091550856305672, 1.3452136827149606] | AUC5 -0.01, p90 +5%, D3 +10% at most | True |
| cost_cpu | 407.17209306028656 | 119.36272137080334 | at most 1.25 x B0 | True |
| cost_gpu | 84.55343957578947 | 6.158514451103084 | at most 84.6 ms per frame (gpu-v2) | True |
| vram | 0.4194304 | 0.228589568 | at most 6 GB | True |
| seeds | None | 0.0 | AUC5 spread over 3 seeds at most 0.005 | True |

## Causal + the baseline's smoother (shared track), candidate - B0

- A2_auc5: 0.067 [0.038, 0.106]
- A3_p90: -1.809 [-2.881, -0.872]
- D1b_p95: -0.114 [-0.250, -0.038]

## Verdict: beats_baseline = True

- guardrails_hold: True
- rule_a: True
- rule_b: True
- guardrails_failed: []
- guardrails_not_measured: []
