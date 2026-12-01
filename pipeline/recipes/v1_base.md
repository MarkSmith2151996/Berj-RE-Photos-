# Frozen daylight base: V1

Base: `review/RE-002/V1.png`. Original: `input/fraser/original.jpg`.
Never overwrite either source. Never take a median of several generations.

One Codex imagegen call with images ordered `[original, berj_edit]` used this verbatim prompt:

> Edit image 1 (original Fraser Plaza photo). Image 2 is a reference ONLY for blue sky and soft puffy cumulus; do not copy its physical features. Convert dusk to natural neutral daylight with a blue sky and soft cumulus. Preserve the exact original composition and all physical details: every building, sign, logo and text, parking line colors and layout, all poles and wires, trees, school and playground, all cars, the green truck, pavement stains, and every other feature in its original position. Do not remove or add objects, crop, zoom, or change viewpoint. Photorealistic daylight conversion only.

Source log: `~/.codex/sessions/2026/11/29/rollout-2026-11-29T00-11-20-01a225b6-ffed-71e1-90ca-806faf236a9a.jsonl`.

Then registration (`pipeline/process_outputs.py`), a Lab Gaussian split at sigma 17 (low band from GPT, high band from the original), the coarse HSV sky blend, and a 35% color push toward Berj's edit.

RE-008 alignment check: both images are 5280×3956; 2,837 SIFT matches have median displacement 0.0183 px and p95 0.1591 px. Reuse RE-007 original-geometry detections, SAM masks and ADE labels without further registration.
