# Fraser lane 1 — empty-lot inventory

Run from the repo root with a local Hugging Face `facebook/sam2.1-hiera-large` model directory (`config.json`, `preprocessor_config.json`, `model.safetensors`):

```sh
nice -n 10 run-capped 6G env RE017_SAM=/path/to/sam2.1-hiera-large RE017_THREADS=4 .venv/bin/python -B pipeline/v3/lane1/find.py
X='/mnt/c/Users/Big A/custodian-shared/ourlian-re-visuals/v3/fraser'
nice -n 10 run-capped 2G .venv/bin/python -B pipeline/v3/lane1/verify.py "$X/round2/lane1"
```

The pinned V1 frame, cached lane-1 detector inventory and visual **classes** (not old dispositions), lane-2 keep/paint maps and repo-local YOLO11m-seg weights are inputs. The targeted strip pass detects on V1, filters through the editable `round2/lane1/lot.json`, and recovers historical IDs by box IoU when possible. Roofs remain holes. Run `find.py --stage prepare` then `--stage publish` to split inference and rendering; optionally run `review.py review/RE-002/V1.png "$X/round2/lane1"` between them for one identity-only vision call. Normal runs do not call Codex.

`round2/lane1/items.json` is an array, with relative paths to native binary body and envelope PNGs per item. `body_px` counts raw exclusive SAM body pixels, without grow or keep subtraction. Intersecting SAM predictions are partitioned by normalized distance to the detection center and model score. `grown_px` is the effective area after fixed four-pixel grow and lot/keep/neighbor exclusion. `shadow_px` counts only new pixels beyond that area in the final envelope. A rejected SAM is flagged `box fallback`. The protected cart corral also has its own body and envelope, for the keep layer. `verification.json` is written after independent readback. The original lane-1 exchange remains the historical run-01 input.
