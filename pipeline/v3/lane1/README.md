# Fraser v3 — lane 1

`find.run(base_path, out_dir)` requires the exact frozen `review/RE-002/V1.png`. It rereads `lot.json` (the outer polygon and exclusion holes), re-gates raw detections and publishes the inventory last. `inventory.json` follows exchange v1; `decision: flag` is a non-removal and `disposition` distinguishes protected (blue) and unsure (yellow). A null detector confidence means a retained RE-007 proposal, not a new detector hit.

```sh
X='/mnt/c/Users/Big A/custodian-shared/ourlian-re-visuals/v3/fraser'
nice -n 10 run-capped 6G .venv/bin/python -B pipeline/v3/lane1/find.py review/RE-002/V1.png "$X/lane1"
nice -n 10 run-capped 2G .venv/bin/python -B pipeline/v3/lane1/verify.py "$X/lane1"
```

Cached raw detections (`visdrone.json`, `coco.json`) are for the pinned frame only. An uncached run needs the models under `RE011_MODELS` (default `/tmp/opencode/re011-models`): the `model.safetensors` from `dronefreak/visdrone-yolo11m` at `21539fa743cbbb3158f5ac4c38c96a00da7ff1d2`, and `large/` containing `config.json`, `preprocessor_config.json` and `model.safetensors` from `facebook/sam2.1-hiera-large`. `RE011_SAM=base-plus` selects a corresponding local `base-plus/`. The COCO model comes from the project’s existing `.deps/yolo11m-seg.pt`. `RE011_THREADS` defaults to twelve. The VisDrone checkpoint is for internal evaluation; the publisher specifies noncommercial research restrictions on the training data/model.

The three native contact sheets and exact Codex prompts/receipts are private under `review/`. `review.py` is an explicit one-time ChatGPT-login vision step; `run()` never invokes a model service. Rerunning `find` incorporates the saved observations only for matching IDs and boxes, and picks up lane 2’s current markings map. Clean-plate rendering and removal approval belong downstream. Growing an envelope does not verify that every pixel in it is temporary.
