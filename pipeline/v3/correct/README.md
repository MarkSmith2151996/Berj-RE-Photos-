# Fraser correction stage

Run in the repo's image venv. Each round creates a new output directory and refuses to overwrite an existing round.

```bash
SHARED='/mnt/c/Users/Big A/custodian-shared/ourlian-re-visuals'
run-capped 6G .venv/bin/python -B -m pipeline.v3.correct \
  "$SHARED/RE-024/final_full.png" --round 1

run-capped 6G .venv/bin/python -B -m pipeline.v3.correct \
  "$SHARED/RE-025/round-01/final_full.png" --round 2 --marks marks.json
```

`marks.json` is a list of `{"id":"wire-join","box":[3900,3250,4250,3470],"note":"Check wire join at the pole"}` entries; boxes use native pixels with right/bottom exclusive. Alternatively use an object containing `marks` and measured `rows` or `lines`. A row has a `box`, a four-corner `target`, and `neighbors` (a list of source four-corner quads in matching order). A line has an `id`, absolute native `a` and `b` endpoints and a two-element `donor` interval as fractions of the line length. The stage validates putative stripes against the source and rejects donors that intersect blocked areas. Marks authorize review, not automatic replacement of every pixel in the box.

The runner restores the graded V1 hard fence first, then scores local candidates against a fixed source ring. A candidate must reduce at least one out-of-gate error without worsening any out-of-gate metric or introducing a new failure within its patch. Unsupported geometry is held for review. Blind vision receipts are advisory and never substitute for frozen pixel gates. No native GPT output is resized to fit; uncertain alternatives are hidden in the PSD. `--no-vision --gpt-budget 0` is an offline replay, and `--gpt-fills` explicitly permits the GPT fallback for asphalt. For the default master, only the removal footprints can differ from graded V1.
