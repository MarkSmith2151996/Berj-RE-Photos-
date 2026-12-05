# Lot outline tools

Run from the project root with OpenCV, NumPy, SciPy, Pillow, and the Codex CLI logged in using ChatGPT. Keep the output folder private: it contains client photographs, crops, masks and vision receipts.

```bash
run-capped 6G python -m pipeline.v3.outline \
  --image /private/photo.png --colormap /private/color-map.png \
  --cars /private/vehicle-bodies.png --out /private/outline-run
```

- **Color map / meaning check:** Omit `--colormap` for an audited built-in Codex image generation. An RGB palette map or a 0–6 indexed map can reuse a prior generation. Classes are lot, concrete, building, street, grass, other property, and other. RTrees asphalt likelihood and >25 px trace/map disagreements propose patches; the model can correct them with bounded category polygons. `--clues` optionally takes a JSON object of category descriptions (no coordinates) to locate and check. See `meaning/patches.json` and `meaning-*.jpg`.
- **Corner tracer:** `vision.trace` uses `fine` (340 px crop, 20 px cell, 2.5×) and `wide` (470 px crop, 32 px cell, 2×). Numbered grids and loose begin/mid/end guides define an overlapping arc. Codex returns `[column,row,x_fraction,y_fraction]` or `unsure`. The tracer validates, maps back to source geometry and joins overlaps along map normals. Calibration uses only line-supported samples by class, penalizing noncoverage. Gray is map fallback. `initial/<preset>/` and `corrected/<preset>/` retain crops, transforms, prompts, answers and receipts.
- **Line tool:** `python -m pipeline.v3.outline.lot_outline_lines --image … --colormap … --cars … --out lot.png --clf rtrees`. `--cars` is optional. The scaled port uses the prototype's 60 trees/depth 14, LSD, 8 px simplification, 90 px minimum span, ±36 px search, 7° angular tolerance, ≥40% support and ≥0.25 class contrast. No model download. Gray is map fallback.
- **Chooser:** `chooser.choose` uses LSD coverage, Lab sharpness, two-sided surface probabilities, and p90 agreement within 4 px. Close conflicts go to a blinded checker. A planted wrong panel must get `none` or the whole batch loses its verdicts. Final geometry uses 0 px building inset and 3 px inward on concrete/grass edges; flush grass-side gutter counts as lot. Spatial presets scale by width/5280. See `stretches.json`, `checker/audit.json`, `summary.json`, and `overlay.jpg`. Rear ownership needs separate parcel evidence.
- **Sector judge:** The CLI also writes `sector-judge/lot.png`, `sector-judge/overlay.jpg`, and the vote log and contact sheets. It compares all four candidates, skips agreement, and sends tied or rejected sectors through one redo. See [judge tools](../judge/TOOLS.md); `--skip-sector-judge` reproduces the older RE-035-only run.

Default cap: 36 vision sessions per preset/pass, 20 meaning batches, 34 checker batches and up to two locator calls. Input-hashed local line caches and image/prompt-hashed vision receipts support replay. Use a fresh output directory for a fresh run. No runtime tool accepts a grading key.
