# RE-009: frozen-V1 cleanup experiments

Private evidence and executable helper:
`/mnt/c/Users/Big A/custodian-shared/ourlian-re-visuals/RE-009/`.

`experiment.py` partitions image work into bounded subprocess stages. From the
project root, using `.venv/bin/python` through `run-capped 6G`:

1. `experiment.py prepare`: six native 1449×1085 crops, fixed/source-protection
   masks, immutable input hashes and assignments covering all 41 remove items.
2. `experiment.py A4`: append the final single-car #21 and paired #27+#28 patch
   trials. Real asphalt high-pass texture, robust road-only BGR plane with
   bounded slope, clipped SAM/YOLO body plus shadow, 10 px growth, 5 px inward
   outer-silhouette feather. Fixed zones, semantics, wires and keep/flag objects
   always win. `refine-21.json` traces a temporary footprint where heuristic
   paint/condition detections incorrectly preserve body highlights/shadow.
3. `experiment.py generate-all`: replay six accepted cached Codex imagegen
   receipts. Actual tool arguments were audited for the verbatim task prompt
   and one crop-only reference. No API calls or keys; no automatic retry.
4. `experiment.py composite-all`: SIFT/RANSAC homography and bounded 6 px dense
   flow registration; per-item surrounding-ring BGR median offset limited to
   ±40, 4 px inward feather, hard mask/protection subtraction and exact outside
   restoration. Every candidate remains diagnostic until visual acceptance.
5. `experiment.py review`, `controls`, `package`: private before/after sheets,
   positive/negative ghost controls, structural compliance, exact decoded-pixel
   identity, immutable-input checks, comparison and final preview.

Six image generations and two read-only Codex vision calls were used. Registration
inlier fractions were 0.883–0.922. All 41 B removals were rejected after visual
review. The automated reviewer's sole pass (#36) erased a cart-corral sign,
posts and diagonal cables; executor inspection rejected it. The calibrated
structural checker nevertheless passes the all-attempted diagnostic: keyed
zones and supplied semantic protection do not exhaust permanent-feature recall.

A retained 22 diagnostic attempts. The revised local ghost gate rejects its
measured bad variants while accepting an unchanged real-asphalt control and
rejecting a +40 gray-level seam control. Limits: residual components at values
outside −14/+20 gray levels must be ≤35 px, Gaussian-3 low-band absolute
residual p95 ≤7, absolute Lab-L ring delta ≤5, seam-gradient ratio ≤1.6. It is
an experiment-local screening rule, not validated general object recognition.

No A single/pair qualified as clean. `B_full.png` therefore equals V1 exactly;
`B_full_2048.jpg` is its resized JPEG preview. Identity applies to decoded
full-size lossless masters before JPEG encoding/resizing. Frozen V1 and original
SHA-256 hashes were verified unchanged. `compare.jpg`, `B_full_2048.jpg` and
`A/` were copied and remotely listed in Berj's `~/Downloads/Ourlian_RE-009/`.
