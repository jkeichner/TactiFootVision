# Held-out leakage: the rule, fixed before the check runs

METRICS forbids images of the same games across the network's training data and the held-out sets. GSR's game ids are anonymous, so games cannot be matched by name. The check compares images.

## What is compared

- **GSR test against SN-Calib train.** GSR test contributes 5 seeded frames per clip (`default_rng(0)`, as for valid). SN-Calib train contributes every image, the label rule's 8,316 among them.
- **SN-Calib test against GSR train.** SN-Calib test contributes every image. GSR train contributes every frame on disk (every 5th), the network's GSR training frames.
- **The reference, GSR valid against SN-Calib train** (the check done in round 2, rerun the same way). There the best cosine was 0.96, and looking at the top pairs showed other games with similar camera angles and no shared footage.

## Features

1. ImageNet ResNet-18, global average pool, 384 x 216 input, L2-normalised: cosine similarity, as in round 2.
2. A near-copy measure: the 32 x 18 grayscale thumbnail, zero mean and unit norm: correlation. This catches the same broadcast frame re-encoded, cropped slightly or resized.

## Decision

A held-out image is **flagged** when its best match in the other set has:

- a ResNet cosine of at least **0.97**, above the 0.96 that different games reached in the reference; or
- a thumbnail correlation of at least **0.95**.

Then:

- A GSR test clip with any flagged frame is **excluded** whole from the held-out score.
- A flagged SN-Calib test image is excluded on its own.
- The exclusion list is committed before any scoring (`results/leakage_heldout.json`).
- The held-out report gives the score with the exclusions as the primary number and the count of excluded units beside it.
- If nothing is flagged, nothing is excluded.

The thresholds are fixed here, before the test images are embedded. They are not changed after seeing the pairs. The 24 most similar pairs of each comparison go to a contact sheet for the owner to look at.
