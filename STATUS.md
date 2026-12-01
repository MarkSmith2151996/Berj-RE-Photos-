# Berj RE Photos Status

## User-Owned Notes

- Purpose: AI-assisted commercial real estate photo editing pipeline for accurate marketing deliverables.
- Current client target: Steve Thomas / Pattah Development retail property set.

<!-- AUTO-MANAGED -->

## Key Config

- Project path: `/home/dev/projects/Berj-RE-Photos-`
- Primary MCP target: `maorcc/gimp-mcp`
- Alternate MCP reference: `abelduarte/gimp-mcp`
- Task prefix: `RE` (older scaffold tasks use `CT`)
- Git branch: `main`

## Architecture

- Phase 1 is a single-image atomic worker architecture.
- `pipeline/` contains photo experiment helpers for contextual tile preparation/blending, SIFT plus bounded optical-flow registration, OCR-region sign-text restoration, seam/local-crop compositing, blind-review layout, and generation-log extraction.
- `agents/editor-worker.md` defines the editing worker prompt for one-image jobs.
- `agents/qa-reviewer.md` reserves the post-edit review role for Phase 2.
- `schemas/edit-instruction.json` defines the job payload consumed by the worker.
- `docs/gimp-mcp-setup.md` captures local worker setup guidance for GIMP and the MCP bridge.
- `scripts/setup-gimp-headless.sh` bootstraps a future worker environment without being executed during scaffold.
- `pipeline/prepare_and_blend.py`: prepares overlapping contextual crops and feather-blends generated tiles.
- `pipeline/process_outputs.py`: registers generated images, restores candidate OCR text bounds, builds seam/local-crop outputs, and exports blind review sheets.
- `pipeline/write_generation_log.py`: extracts time, dimensions, and output records from the RE-001 Codex sessions.
- `pipeline/finish_v2.py`, `pipeline/run.py`, and `pipeline/package_re002.py`: deterministic Lab detail transfer/sky blend/grade, reusable command wrapper, and Fraser RE-002 review packaging.
- `pipeline/protection.py`: answer-key rectangle mask export and protected/no-touch distortion measurement; not a semantic detector.
- RE-007's default `pipeline/run.py` delegates to `full_pipeline.py`: audited A/B generations, native ADE/YOLO/SAM2 stages, daylight finishing, Codex Rule #1 decisions, exemplar-first contained cleanup, calibrated checks, and private delivery/review packaging. Each heavy stage is a bounded subprocess. `--legacy` retains the earlier runner. RE-008 freezes future daylight work at old V1; its task-local offline execution reuses this cleanup code without invoking the generation stages.
- `pipeline/requirements.txt` and `pipeline/README.md`: Python dependencies and helper usage.
- `input/fraser/`: RE-001 source and Berj target-look reference inputs.

## File Map

- `pipeline/recipes/re009_cleanup.md`: private experiment launcher stages, revised local ghost limits, clean-plate registration/compositing, zero-approved-removal outcome and verified Mac delivery.
- `pipeline/recipes/v1_base.md`: frozen V1 prompt, source rollout, finishing recipe and original-geometry alignment evidence.
- `README.md`: project overview, architecture, roadmap, revenue model, and current known issues.
- `STATUS.md`: living project state and file map.
- `.gitignore`: ignores local dependency clones and log output from setup experiments.
- `agents/editor-worker.md`: core system prompt for the atomic editor worker.
- `agents/qa-reviewer.md`: Phase 2 reviewer stub.
- `docs/BLOCKERS.md`: concrete runtime blocker report for CT-040 on WSL.
- `schemas/edit-instruction.json`: edit job schema.
- `docs/gimp-mcp-setup.md`: setup guide for GIMP and gimp-mcp.
- `scripts/setup-gimp-headless.sh`: bootstrap script for local headless-capable setup.
- `pipeline/protection.py`: coarse Fraser protected/no-touch/lighting/review masks and preview overlay.
- `pipeline/full_pipeline.py`, `pipeline/codex_images.py`, `pipeline/vision_judge.py`: stage orchestration, verbatim image-tool receipts, and Codex-only find/judge.
- `pipeline/persistent_models.py`, `pipeline/lighting_masks.py`: native overlapping ADE/YOLO tiles, single-load SAM2 box outlines, and auditable window supplements.
- `pipeline/daylight_stack.py`, `pipeline/compliance.py`: registered per-recipe low-band medians, source-guided finishing, and calibrated structural controls.
- `pipeline/contained_cleanup.py`, `pipeline/cleanup_stage.py`: condition/protection subtraction, shadow support, numbered group masks, contained layers and cached `--keep` recomposition.
- `pipeline/asphalt_patch.py`, `pipeline/cleanup_clone.py`: same-depth real asphalt exemplars, NORMAL_CLONE, observed stripe continuation, ghost metrics and gated fallbacks.
- `pipeline/delivery_re007.py`, `pipeline/report_re007.py`, `pipeline/verify_delivery.py`, `pipeline/test_containment.py`: private PSD/JPEG/review/report packaging, independent output verification and containment/shadow/clone behavior tests.

## Last 10 Changes

- `RE-009`: ran 22 private A patch attempts and six verbatim-prompt Codex clean plates covering all 41 remove items, with two vision reviews. Registered plates improve interior fill but clipped/protected body edges leave ghosts; no A/B removal approved. Automated review's sole B pass (#36) erased a cart-corral sign/posts/cables and was rejected on direct inspection. Revised local ghost gate passes real-asphalt positive and rejects seam negative controls. Lossless final equals V1, source hashes unchanged; comparison, 2048 preview and A folder delivered to Berj's Mac. Details/re-run commands: private RE-009/report.md.
- `RE-008`: reused aligned old V1 and unchanged RE-007 detections/decisions for a zero-GPT patch/LaMa run (208.4s). All 41 removals retained: 9 protection/containment blocks, 8 numeric failures, 24 visibly bad fills. Final master equals V1; requested JPGs plus attempted-fill review delivered to Berj's Mac `~/Downloads/Ourlian_RE-008/`. Report and task-local re-run commands are in the private RE-008 shared folder. RE-007 closure refused due to another session's ownership.
- `RE-005`: replaced Gaussian luminance-only finishing with original-guided Lab detail transfer and removed rectangle restoration/220 px feather; installed and ran Mask2Former ADE20K, created comparison sheets, and documented that semantic window/sign/lamp detections and targeted crop generations remain inadequate/unimplemented. Outputs are review-only in the RE-005 shared folder.
- `RE-004`: added luminance-only finishing, answer-key/PSD zone restoration, default bounded warm-pixel dimming, Codex imagegen CLI orchestration, distortion and review packaging. Residual lights and a foreground tonal transition remain; see the task-folder report.
- `RE-001`: added the image comparison helpers and ran Fraser Plaza A/B/C1/C2/C3 and Stage 2 experiments. Results, raw outputs, generation receipts, blind sheet and report are in the RE-001 task folder. Paired-tile checker was blocked by the configured GPT proxy timing out; generated variants show fidelity artifacts and are not production-approved.
- `RE-002`: added Lab detail-transfer finishing, coarse sky blend, reference grade, reusable finishing CLI, and Fraser V1/V2 comparison/QA package. Vehicle removal and autonomous generation remain blocked; full report and review assets are in the RE-002 shared task folder.
- `CT-059`: tested GPT-5.4 proxy image-output capability; chat completions returned only text with a sandbox image reference, while `/images/edits` and `/images/generations` returned 404.
- `CT-039`: scaffolded the repository with README, STATUS, agent prompts, edit schema, setup guide, `.gitignore`, and bootstrap script for GIMP MCP worker setup.
- `CT-040`: installed GIMP 2.10 plus xvfb on WSL, tested both MCP candidates, and documented that the atomic MCP workflow is blocked because both bridges require the GIMP 3 API.

## Known Issues

- RE-009 confirms the supplied permanent/paint/condition masks have incomplete and false-positive coverage around vehicles: body highlight/shadow fragments survive subtraction, while an unmasked cart-corral sign can disappear. SIFT registration succeeds (0.883–0.922 inliers), and calibrated keyed-zone compliance can still pass visibly invalid masked clean-plate candidates. The new ghost thresholds are local screening controls, not broadly validated detection.
- RE-008 confirms RE-007 numeric ghost checks can pass obvious vehicle fragments and polygonal patch seams; local crop review rejected all 9 numerically passing groups. The final RE-008 JPGs therefore contain zero removals. Existing cleanup CLI has mandatory GPT fallbacks/QA and no offline flag; RE-008 bypasses only those blocks in a private task-local launcher, leaving repository cleanup code unchanged.
- `maorcc/gimp-mcp` upstream docs still describe a plugin-started server from inside GIMP rather than a clearly documented unattended private headless worker flow.
- The scaffold intentionally does not run GIMP or validate the MCP bridge yet because that is outside this task's scope.
- WSL currently exposes `gimp 2.10.36`, not GIMP 3.x, and both tested MCP bridges require `Gimp 3.0` bindings.
- The fallback bridge also depends on `python-fu-eval`, which was not available in the tested GIMP 2.10 batch path.
- The `100.95.20.98:4096` GPT vision proxy timed out during RE-001; the requested automated tile-by-tile checker remains unverified. Manual preview scores are recorded as provisional only.
- Codex image generation returned 1449×1085/1086 for the full image and tile calls, below the 5280×3956 source. Upscaling and masking were required; sign text, markings, and details still drifted in candidate outputs.
- RE-004 protection uses answer-key and PSD bounding boxes, not semantic segmentation. The warm-light pass is an HSV threshold heuristic, and the candidate still shows residual lights and a foreground tonal boundary. Require full-resolution human review before delivery.
