# Masked photo toolbox

This is a standalone Python editor for aligned 8-bit RGB photos. Each image edit adds a named,
cropped layer. The selection is a grayscale write mask; a zero byte means the pixel cannot
change. GIMP only receives a bounded scratch crop, and its result is composited back through
the selection in Python. Export lossless PNG for verification; use JPEG only as a preview.

## Use it

```bash
python -m pipeline.v3.toolbox init /private/edit.jsonl /private/base.png
python -m pipeline.v3.toolbox apply /private/edit.jsonl select '{"polygons":[[[20,30],[60,30],[52,65]]],"feather":1.2}'
python -m pipeline.v3.toolbox apply /private/edit.jsonl clone '{"offset":[-10,20],"name":"pavement"}'
python -m pipeline.v3.toolbox apply /private/edit.jsonl export '{"output":"/private/final.png"}'
python -m pipeline.v3.toolbox replay /private/edit.jsonl /private/rebuilt.png
cmp /private/final.png /private/rebuilt.png
```

From Python, use `Editor(base, recipe)` and `editor.apply(tool, **settings)`. `editor.render()`
and `editor.selection` return copies. `replay(recipe, output)` reads and rebuilds the stack.
For many edits, keep the editor in one Python process; the CLI rebuilds it for each command.

| Tool | Settings |
|---|---|
| `select` | Any combination of `polygons`, grayscale `mask` file, `box` (x0,y0,x1,y1; right and bottom excluded), `color` (`space`: `rgb` or `hsv`, `low`, `high`); they intersect. OpenCV 8-bit HSV uses H=0–179, S,V=0–255; reversed H bounds cross red. `grow`, `shrink` are pixels; `feather` is Gaussian sigma in pixels, inward only. `combine`: `replace`, `union`, `intersect`, `subtract`. |
| `heal` | `ring` (default 32 px), `context` (Resynthesizer ordering, default 1), `neighbors`, `tries`, `timeout`. Use `same_surface:true` with a grayscale `surface_mask` to admit same-material donors only. It does not guess surface types. Exclude paint, objects or unsuitable shadows in this donor mask. Context can read pixels outside the selection, but cannot write there. |
| `clone` / `patch` | `offset:[dx,dy]` selects the donor at destination + offset. Optional `source` layer name; default `current`. |
| `history_brush` | `source` is `base` (default), an earlier edit layer (composited through that layer), or a registered reference. The tool does not register a reference or detect objects. |
| `adjust` | `kind:levels` with `black`, `white`, `gamma`; `curves` with ordered `[input,output]` points in 0–255; `hue_saturation` with `hue` in degrees and fractional `saturation` and `lightness` (HSV value); `vibrance`, `dodge`, `burn` with `amount`. |
| `add` / `mask` | `add` a same-size image `path` into the selection, or `reference:true` with `name` to register a hidden source. `mask` takes a grayscale file and changes only the top edit's alpha, within both its original footprint and the current selection. |
| `undo` / `export` | Undo the last layer change or reference import; undo uses that edit's recorded footprint rather than the current cursor selection. Export `output` as RGB PNG preserving the base ICC profile. |

Every successful command appends one JSON Lines receipt: tool, settings, selection SHA-256,
input asset hashes, affected crop, changed-pixel count and result hash. Export also records
the actual PNG hash. Replay checks those receipts and executes heals again; it never rewrites
past export paths. Keep the original base and input masks at their recorded locations. Match
the runtime and the versions of Pillow, PNG/zlib, NumPy, OpenCV, GIMP and its plugin for exact
bytes. The tested path uses a single-threaded plugin build with Resynthesizer's existing fixed seed.

## GIMP 2.10 setup on Ubuntu 24.04 / WSL

The tested engine is `gimp-console` 2.10.36, using Script-Fu and the native
`plug-in-resynthesizer` procedure. Ubuntu Noble's `gimp-plugin-registry` 9.20240404 doesn't
ship this binary. Use upstream Resynthesizer **v2.0.3** (commit `b10d6ed3a90a3be02dd338ea32bf44f1d08edafe`).
After installing `gimp`, `libgimp2.0-dev`, `intltool` and the C build tools, clone that tag
outside this repo. In `lib/buildSwitches.h` remove `#define SYNTH_THREADED TRUE` so thread
scheduling cannot change the fill. Run `NOCONFIGURE=1 ./autogen.sh`, `./configure --disable-python`,
and `make`. Place only the built `src/resynthesizer/resynthesizer` in the `plug-ins/` directory of
a dedicated writable profile (e.g. `~/.local/share/ourlian-toolbox/gimp2`), and export
`GIMP2_DIRECTORY` to that profile. No Python-Fu or display server is needed on this setup.

Tests use synthetic images: `python -m unittest pipeline.v3.toolbox.test_toolbox -v`.
Set `TOOLBOX_TEST_GIMP=1` with a working profile to include the same-surface heal/replay test.
