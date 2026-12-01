# Fraser clean plates (lane 3)

Lane 5 can use `from pipeline.v3.lane3.gpt_fill import generate` from the repository root. For example, with a private output directory and a binary `uint8` mask in crop-local coordinates:

```python
results = generate(base_png, [{
    'crop_id': 'corral-medium',
    'box': [2712, 1800, 3736, 2568],  # frame xyxy; right and bottom exclusive
    'mask': crop_local_grown_mask,
    'output_dir': private_output_directory,
}], 'c', 1)
```

The function takes a PNG path or a BGR8 array and returns one record per attempt. A successful `registered` PNG fills the **entire box**; only use it through a separately verified edit mask after clipping against the current keep layer. `receipt.tool_calls` includes the exact prompt and referenced image path from the Codex session log. A slot is bound to its input; use a new output directory for a different base and a new replicate number to retry a rejection. The caller sets the attempt budget when using this library directly.

From the repository root using the ChatGPT-login Codex CLI:

```sh
nice -n 10 run-capped 6G .venv/bin/python -B -m pipeline.v3.lane3.run plan
nice -n 10 run-capped 6G .venv/bin/python -B -m pipeline.v3.lane3.run batch --workers 8
nice -n 10 run-capped 6G .venv/bin/python -B -m pipeline.v3.lane3.run batch --extra --workers 8
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 10 run-capped 6G .venv/bin/python -B -m pipeline.v3.lane3.score all --final
nice -n 10 run-capped 6G .venv/bin/python -B -m pipeline.v3.lane3.review all
```

`plan.json` pins the generation inventory, masks, keep source and base. `--final` scores existing full crops against the available lane 1/lane 2 outputs; every score identifies its actual mask versions. `candidates.json` is the exchange index, `ranked.json` is the deterministic numeric shortlist, and `best-of.md` links to the native-scale comparisons. Numeric scores and Codex rankings are diagnostics; they do not approve permanent-feature changes or client output.
