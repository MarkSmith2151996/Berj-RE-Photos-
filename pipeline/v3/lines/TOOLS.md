# Property photo lines

```bash
run-capped 6G .venv/bin/python -B -m pipeline.v3.lines all \
  --image /private/new-photo/daylight.png --slab /private/new-photo/cleared.png \
  --outline /private/new-photo/lot.png --keep /private/new-photo/keep.png \
  --original /private/new-photo/original.jpg --out /private/new-photo/lines \
  --vision-limit 60
```

The five required inputs refer to one photo. Four image/mask layers must share the same native frame. The original supplies metadata and may be a different size. `--paint` and `--occlusion` optionally point to same-frame prior paint and vehicle masks. `--vision-limit 0` runs offline without judging. Keep the output private; never archive its `private_tiles/` directory.

| CLI stage | Callable | Output |
|---|---|---|
| `wipe` | `wipe.paint_wipe(photo)` | Clean master, replay alpha, and donor/residual ledger |
| `registration` | `__main__.register_camera(photo)` | Camera and registration JSON and optional ephemeral imagery |
| `layout` | `layout.build_layout(photo)` | Registration, native and ground vectors, per-row measurements, palettes and source overlays |
| `render` | `render.render_lines(photo)` | Both q93 JPEGs, lossless frames, separable paint alpha, and containment checks |
| `judge` | `__main__.judge_lines(photo, workers, limit)` | Codex ChatGPT-login, line-specific blind votes and planted controls |
| `all` | `__main__.run_lines(photo, workers=…, vision_limit=…)` | Ordered wipe/layout (includes registration)/render/judge in separate processes |

An optional `--recipe` private JSON can supply measured observations (`visible_markings`: type, color, photo_px, optional fill; `rows`: color, visible indices, lines_px; `paint_flag_boxes`: XYXY inspector regions). This lets geometric or symbolic traces that the conservative streak detector misses enter from independent per-photo evidence. No recipe is required to execute. Automatic detection is not a completeness or classification guarantee; a review pass is still required for ADA symbols, hatch boundaries, arrows, and stop bars. Hidden strokes are limited to bracketed missing indices over supplied occlusions. Areas without an observed row or marking receive no paint by default.

`reference_scale` can specify independently measured `feet` and `photo_px` for two ground points. Without physical height or that distance the camera falls back to row geometry, with **relative** coordinates and approximate paint widths: a single uncalibrated image cannot recover absolute feet. Height derived from relative altitude is approximate. Registration calculates the imagery footprint from per-photo metadata and measured rows; missing or unusable imagery falls back to patterns. Automatically paired satellite streaks are diagnostics; only same-zoom, same-footprint `satellite_ties` with `satellite_zoom` and `satellite_tile_bounds` and a successful held-out audit authorize aerial paint. Sampled colors and geometry are per photo. Image-space detection and raster settings use native-width scaling; 4× subpixel sampling is resolution independent.
