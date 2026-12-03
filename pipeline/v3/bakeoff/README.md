# Fraser fill-method bake-off (RE-027)

Run from the repo root using Python 3.12, NumPy, OpenCV headless,
scikit-learn, PyPatchMatch 2.2, and ONNX Runtime. Point `--migan` at the
official `migan_pipeline_v2.onnx` from the upstream README. Point `--masks`
at the private `v3/fraser/round2/lane1` directory.

1. Run `run-capped 6G python -m pipeline.v3.bakeoff.run --out OUT --work WORK --masks MASKS --migan WEIGHTS --gpt GPT_WORK --phase initial`.
2. For subscription Codex crops, pass the third return value of `cases.fake(name)` or `cases.real(name, masks)` to `external.prepare_gpt(GPT_WORK/name, case)`. Call `external.generate(GPT_WORK/name)` once per site. It records one attempt per site and rejects unaudited and wrong-size outputs. Leave GPT_WORK empty for a CPU-only replay.
3. Repeat the CLI with `--phase gpt`, `--phase hybrid`, and `--phase vision`, in order. Local scoring uses bounded per-site processes. Vision opens a fresh Codex session for each anonymous sheet.
4. Publish with `run-capped 6G python -m pipeline.v3.bakeoff.report --out OUT --work WORK --gpt GPT_WORK --model WEIGHTS --elapsed SECONDS`.

`WORK` holds native crop renders and local scoring records. `OUT` holds
the report, comparison sheets, separate answer key, scores and receipts.
The report is review-only; the pipeline is standalone.
