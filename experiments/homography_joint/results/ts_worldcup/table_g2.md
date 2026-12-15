| Row | track | AUC5 (grid) | p90 m | success@1 m | D1 p95 m | D1b p95 m | availability | worst sequence, causal D1b p95 m |
|---|---|---|---|---|---|---|---|---|
| P-final | causal | 0.954 | 0.340 | 0.999 | 0.762 | 0.110 | 1.000 | 2014_Match_Highlights3_clip_00018-2 0.978 |
| P-final | final | 0.954 | 0.338 | 0.999 | 0.756 | 0.037 | 1.000 |  |
| P-final-g2 | causal | 0.954 | 0.340 | 0.999 | 0.773 | 0.109 | 1.000 | 2014_Match_Highlights3_clip_00018-2 0.961 |
| P-final-g2 | final | 0.954 | 0.338 | 0.999 | 0.756 | 0.037 | 1.000 |  |
| P-final-seed1 | causal | 0.954 | 0.339 | 0.999 | 0.750 | 0.106 | 1.000 | 2014_Match_Highlights3_clip_00018-2 0.881 |
| P-final-seed1 | final | 0.954 | 0.337 | 0.999 | 0.756 | 0.035 | 1.000 |  |
| P-final-seed1-g2 | causal | 0.954 | 0.339 | 0.999 | 0.750 | 0.106 | 1.000 | 2014_Match_Highlights3_clip_00018-2 0.881 |
| P-final-seed1-g2 | final | 0.954 | 0.337 | 0.999 | 0.756 | 0.035 | 1.000 |  |
| P-final-seed2 | causal | 0.954 | 0.336 | 1.000 | 0.758 | 0.112 | 1.000 | 2014_Match_Highlights3_clip_00018-2 0.887 |
| P-final-seed2 | final | 0.955 | 0.334 | 0.999 | 0.758 | 0.037 | 1.000 |  |
| P-final-seed2-g2 | causal | 0.954 | 0.336 | 1.000 | 0.758 | 0.112 | 1.000 | 2014_Match_Highlights3_clip_00018-2 0.887 |
| P-final-seed2-g2 | final | 0.955 | 0.334 | 0.999 | 0.758 | 0.037 | 1.000 |  |
| P-final-gweights | causal | 0.954 | 0.339 | 0.999 | 0.757 | 0.105 | 1.000 | 2014_Match_Highlights3_clip_00018-2 0.682 |
| P-final-gweights | final | 0.954 | 0.338 | 0.999 | 0.754 | 0.037 | 1.000 |  |
| P-final-gweights-g2 | causal | 0.954 | 0.340 | 0.999 | 0.766 | 0.101 | 1.000 | 2014_Match_Highlights3_clip_00018-2 0.515 |
| P-final-gweights-g2 | final | 0.954 | 0.338 | 0.999 | 0.754 | 0.037 | 1.000 |  |

| weights | final identical | D1b p95 diff [95 %] | D1 p95 diff [95 %] | AUC5 diff | p90 diff | 1 | 2 | 3 |
|---|---|---|---|---|---|---|---|---|
| P-final | True | -0.0004 [-0.0012, +0.0000] | +0.0114 [+0.0000, +0.0342] | -0.0000 | +0.0004 | True | True | True |
| P-final-seed1 | True | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 | +0.0000 | True | True | True |
| P-final-seed2 | True | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 | +0.0000 | True | True | True |
| P-final-gweights | True | -0.0039 [-0.0117, +0.0000] | +0.0094 [+0.0000, +0.0282] | -0.0000 | +0.0008 | True | True | True |

Verdict: **adopted**
