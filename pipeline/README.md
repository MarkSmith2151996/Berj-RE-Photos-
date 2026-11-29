# Fraser photo experiment helpers

The image-generation calls for RE-001 use Codex CLI's built-in image-generation tool. The Python helpers below handle the deterministic parts; they do not call an image-generation or vision API.

Install dependencies into a virtual environment using `pipeline/requirements.txt`.

```bash
python3 -m venv .venv
.venv/bin/pip install -r pipeline/requirements.txt
```

Prepare a 4×4 set of contextual crops with 10% overlap:

```bash
.venv/bin/python pipeline/prepare_and_blend.py prepare input.jpg tiles/inputs --grid 4 --overlap 0.10
```

After saving each generated tile as `r1c1.png` … `r4c4.png`:

```bash
.venv/bin/python pipeline/prepare_and_blend.py blend tiles/inputs/manifest.json tiles/generated stage1/raw/B.png
```

Other operations in `process_outputs.py` are exposed as subcommands (`register`, `restore-text`, `seam-variants`, `pack-seams`, `apply-packed-seams`, `edit-crop`, `paste-crop`, and `blind-review`). `write_generation_log.py` reconstructs the generation receipt from Codex session JSONL logs; it is specific to the current RE-001 Codex history, not a general-purpose logger. Built-in image generation must still be invoked through an authorized Codex CLI session and is not runnable as a standalone Python API call.

## RE-002 finishing

`run.py <input.jpg> --lighting-image <daylight-image> --out <directory>` performs Lab low-frequency lighting transfer, a bounded blue-sky blend, and a restrained reference grade. `--reference` selects the look reference (defaults to `input/fraser/berj_edit.jpg`); `--grade-strength` is 0–1 and defaults to 0.35. The lighting image must already exist and be compositionally aligned. This command does not generate the lighting image, segment/remove vehicles, repair oil stains, or run visual QA. `finish_v2.py` contains the deterministic finishing logic; `package_re002.py` assembles the Fraser comparison review assets.
