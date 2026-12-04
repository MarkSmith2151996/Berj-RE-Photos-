# Concrete-only clean plate tools

The photo-agnostic functions live in `concrete.py`; `concrete_review.py` is the Fraser recipe. All arrays share the source photo's pixel coordinates unless a crop offset is recorded. Supply new masks and crop bounds for a different photo; no site segmentation is implied.

| Tool | Inputs → outputs | RE-031 preset |
|---|---|---|
| `prepare`, `frame_43` | Source RGB, keep-context and fixed-landmark masks, native ROI → padded input PNG, fixed mask and crop offsets/hashes | 4:3, neutral 128 outside context; four overlapping tiles for the split plate |
| `generate` | A crop job and immutable attempt name → raw PNG, exact request, CLI and session receipts | built-in Codex image tool, exact `PROMPT`, one call per attempt; review wrapper caps requests at ten |
| `align` | Reference crop, annotated fixed features, raw generation → native warped crop, coverage mask, transform/residual receipt | SIFT on up to 1449 px working width; native 3 px RANSAC; masked homography ECC, bounded by residual and corner displacement |
| `merge_tiles` | Native crop offsets, aligned plates/support and lot mask → tone-matched mosaic plus support and overlap offsets | overlap median BGR offset, ±24 limit, 180 native px feather |
| `inward`, `Stack.add` | Native slab and pavement mask, or original image and visible-fixture mask → contained cropped RGBA layers with offsets, exact normal blend | 14 px inward lot edge; keep layer exact at full alpha; protect only source-visible fixtures |
| `conditions`, `condition_layers` | Source, open surface excluding paint/cutouts/keep, water mask, target plate → typed component masks, RGBA condition layers | σ24 local tone, −6 luminance threshold, size/shape/edge heuristics, component-local BGR ring gain limited to 0.68–1.40, 3 px feather |
| `concrete_review` | Fraser private exchange assets → overlays, builds, QA, PSD and phone sheets | Paint and grain off by default. Condition classifications are review candidates, not an exhaustive site survey. |

Replay from the repository with the existing OpenCV/Pillow/NumPy environment and `psd-tools` for PSD or `ultralytics` for detector QA:

```sh
out='/mnt/c/Users/Big A/custodian-shared/ourlian-re-visuals/RE-031'
run-capped 6G .venv/bin/python -m pipeline.v3.cleanslate.concrete_review "$out" restack A
```

Pass `L1` or `L2` to restack another build. `setup`, `generate <job> --attempt <id>`, `build <name>`, `detect <name>`, `sheets`, `psd`, and `blind` are separate stages. `generate … --unmasked` is the bounded context fallback. Raw attempts are retained. A geometry failure leaves the tile blocked; it does not pull features from open pavement to force a fit.
