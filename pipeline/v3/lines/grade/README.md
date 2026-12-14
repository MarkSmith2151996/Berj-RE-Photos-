# Blind parking-marking review

`python -m pipeline.v3.lines.grade` is a three-stage, overlay-only CLI. Supply a frozen photo and camera map in the same native pixel frame. All spatial inputs are in ground feet.

```bash
python -m pipeline.v3.lines.grade prepare --work "$scratch" \
  --bounds "$polygon_json" --sector "$sector_id" --photo "$photo" --camera "$camera" \
  --drone "$trace" --aerial "$placed" --map "$classes" --lot "$lot" \
  --objects "$standing_objects" --wires "$wires"
python -m pipeline.v3.lines.grade grade --work "$scratch" --model "$login_model" --effort xhigh
python -m pipeline.v3.lines.grade render --work "$scratch" \
  --bounds "$polygon_json" --sector "$sector_id" --photo "$photo" --camera "$camera" \
  --drone "$trace" --merged "$earlier_merge" --pictures "$private_jpgs" --shared "$vector_output"
```

The bounds file is an array of polygon vertices. `--sector` is optional: it includes explicitly tagged drone strokes as well as strokes from overlapping tiles within the polygon, and selects the prior comparison marks by tag. The drone schema is the metric `lines`/`zones`/`grids` trace; the aerial and prior-merge schemas contain `marks` with `ground_ft`. The masks are in the native photo frame. Use `--hard` at preparation when a separate exclusion mask is available. `--settings` accepts JSON overrides of the named `Settings` defaults; later stages use the staged settings.

Preparation groups explicit lines and expands any already-traced stripe grids without refitting. It tests whole-mark aerial poses against masked directory-local photo evidence, then pairs by geometry. Pure-blue groups fit against the blue strip channel; the reported cross-source paint comparison uses both channels for fairness. The grading stage employs independent login-backed sessions and writes `progress.json` after submission and receipt. Run it as a detached, memory- and time-capped job with the project's Python and Codex on `PATH`. The session workspaces receive only opaque card names and anonymized JPGs, while the parent holds the keys and scores. The runner refuses to repeat a started work folder. A missing or conflicting required vote is held out, and the session cap is not exceeded.

The shared `graded.json` records all sector candidates and decisions, score and pose evidence, exclusions, and the accepted strokes in metric and photo coordinates. SVGs contain vectors only. JPGs are review material and belong in private scratch or explicitly authorized private delivery. No production paint is generated. A painted junction can be difficult to distinguish from an accidental overlap, and an obscured fill remains a prediction.
