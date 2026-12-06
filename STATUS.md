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
- Fraser v3 lane 3 supplies registered Codex clean plates and masked diagnostics to lane 5 through the private exchange index.
- Fraser v3 lanes exchange native-resolution inputs in the private `v3/fraser` folder. Lane 0 supplies fallback masks and independent SHA-256-pinned checks.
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
- Fraser v3 lane 1 builds the editable lot, candidate envelopes and grouped car-rule inventory from the frozen V1 frame. Lane 2 markings provide a keep-and-flag rule; downstream assembly uses the inventory with the independent keep mask and fill checks.
- The standalone v3 outline CLI combines map semantics, native lines and Codex grid traces into a review mask with per-stretch provenance.
- The v3 outline CLI also runs the preset-driven sector judge: randomized blind ballots, planted-error controls, one scoped repaint/rejudge, and stitched results with per-sector provenance.
- V3 lines accepts per-photo originals and registered slab/masks, with bounded paint wipe, county-first whole-template fitting, layered rendering, and blind appearance QA. Jobs lacking metric or aerial evidence record those fallbacks in their private output.
- A photo-first lines route locks lens intrinsics, rectifies to a metric bird’s-eye plane, and fits repeated V1 paint before using adjacent overhead layout offsets to fill gaps. Reference imagery is ephemeral.
- The placement-only lines route consumes calibrated photos and existing metric vectors, and produces review overlays and confidence ledgers without rendering replacement paint.
- Fraser v3 lane 2 replays source-visible fixture and paint traces on frozen V1. The exchange is review-required and has no certified paint continuation strips.
- Fraser round 3a combines frozen V1, round-2 masks and lane-2 traces into independent ground, skeleton and cleanup-decision previews.
- Fraser skeleton v2 compares original dusk paint with registered V1, classifies supported paint by role and fits review-only row/zone geometry in the source frame.
- v3 `lotmodel` fits repeated stalls on a metric ground-plane warp of the source and projects hidden-only repair and protection masks back into the original frame. Stage 7 consumes the source- and removal-bound model after assembly.
- `pipeline/requirements.txt` and `pipeline/README.md`: Python dependencies and helper usage.
- `input/fraser/`: RE-001 source and Berj target-look reference inputs.

## File Map

- `pipeline/v3/run.py`, `config.yaml`, and `lane5/`: Fraser staged run, input provenance, masked candidate selection, golden-hour variants, layered delivery, private review and verification.
- `pipeline/v3/lane5/review_run02.py`: full-lot review JPEGs, ranked native contact sheet, numbered overlay, per-item containment ledger and capped first-impression reviews.
- `pipeline/v3/round3_review.py`, `pipeline/v3/geometry/rectify.py`, `pipeline/v3/skeleton/fit.py`: CPU-only round 3a replay, local ground and shadow estimation, source-supported paint and occlusion hypotheses.
- `pipeline/v3/skeleton_v2/`: source/V1 registration and adaptive paint pickup, Fraser review windows, projective row consensus, bounded zone interpolation, and review telemetry export.
- `pipeline/v3/lotmodel/`: skyline/stall camera fit, native-source rectification, layout proposals from one Codex vision call, periodic paint fit, mask/overlay export, and an independent checker. Launch with `pipeline/v3/run.py --stage lotmodel` or `pipeline.v3.tools.operations run_stage --stages lotmodel`.
- `pipeline/v3/cleanslate/fraser.py`: standalone RE-022 experiment for approximate Esri comparison, source-first restriping, CPU LaMa fills and native review rollback. Not integrated into the staged runner.
- `pipeline/v3/cleanslate/fraser_v2.py`: standalone RE-023 native donor/GPT comparison, frozen asphalt gates, modeled restripe, fixture traces and blind hand-edit benchmark.
- `pipeline/v3/cleanslate/fraser_v3.py`: RE-024 aerial registration audit, bounded native paint replay, dry foreground donor repair, exact inventory keep layer, and final-frame RE-023 gate rescore.
- `pipeline/v3/cleanslate/whole_lot.py` and `whole_lot_review.py`: RE-028 whole-image clean plates, audited Codex calls, fixed-structure registration, QA, and private review sheets.
- `pipeline/v3/cleanslate/layered.py`: RE-029 A2/V1 listing and refresh layers, shared masks, yardstick/YOLO checks and private sheets.
- `pipeline/v3/cleanslate/layered_followup.py`: RE-029 per-target QA and reversible review deltas for the center shaft, Savvy and truck hatch.
- `pipeline/v3/cleanslate/slab_round2.py` and `slab_review.py`: RE-030 two native slab fields, source-condition RGBA stacks, same-photo fixture donor patches, grouped PSD export and comparable cutout checks.
- `pipeline/v3/cleanslate/concrete.py`, `concrete_review.py`, `TOOLS.md`: RE-031 concrete-only crop, fixed-landmark alignment, feathered tile merge, typed source-condition layers and grouped Fraser review export.
- `pipeline/v3/inspect/`: native defect checks, independent Codex image-pair review, separate answer-key scoring, and the Fraser repair adapter.
- `pipeline/v3/inspect/v2.py`, `refine.py`: registered-pair ranking and private-recipe L2 repair layers with PSD recomposition proof.
- `pipeline/v3/cleanslate/{outline,strip_fill,ground_features}.py` and `pipeline/v3/inspect/v3.py`: native typed outline/QA, bounded same-row fills, permanent-feature proposals and replay, and edge-band/feature inspection.
- `pipeline/v3/outline/`: reusable lot outline runner, scaled line tool, grid tracer, meaning adjudication, controlled chooser and overlays. See its `TOOLS.md`.
- `pipeline/v3/judge/`: reusable sector vote engine, outline preset, standalone CLI, guarded Codex backend, native repaint redo, and review sheets. See its `TOOLS.md`.
- `pipeline/v3/lines/`: per-photo paint wipe, public county / Google Chrome capture, metric `templates.py`, `landmarks.py` pairing and registration, `template_fit.py` placement, `run_templates.py` orchestration, alpha renderer and paired pattern judge. See `pipeline/v3/lines/TOOLS.md`.
- `pipeline/v3/lines/{camera,lattice,photo_first,photo_first_judge}.py`: fixed-intrinsics camera lock, bird’s-eye warp, discrete stall identity, short anchored chains, confidence overlays and top-down pattern ballots.
- `pipeline/v3/lines/placement_v2/`: full-circle ridge registration, rigid double-row fitting, holdout tests, stripe evidence and review-only export.
- `pipeline/v3/correct/`: standalone native Fraser correction CLI, frozen local checks, rollback ledger, blind retouch-tile review, and PNG/PSD delivery.
- `pipeline/v3/yardstick/` and `pipeline/v3/remover/`: standalone offline Fraser fake-hole scoring, visible-stub row fit, center-row compositing and comparison packaging.
- `pipeline/v3/bakeoff/`: standalone Fraser method replay, frozen judging, and private comparison packaging. See its README for prerequisites and phase commands.

- `pipeline/v3/lane0/`: regenerate stand-in masks and replay the known calibration controls.
- `pipeline/v3/checks/`: pixel containment, asphalt residuals, fixed-zone fidelity, blind crop sheets and lock verification.

- `pipeline/v3/lane4/local_fill.py`: CPU LaMa and same-depth asphalt quilting with robust ring matching, real grain, and inward-only compositing.
- `pipeline/v3/lane4/markings_repair.py`: rectified paint reconstruction from verified strips; emits pixel-level provenance and review flags.
- `pipeline/v3/lane4/experiment.py`, `score.py`, `repair_review.py`, `report.py`: private Fraser benchmark, lane-0 checks, native comparison sheets and task report.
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
- `pipeline/v3/lane1/find.py`, `models.py`, `review.py`, `verify.py`: native-frame VisDrone/COCO proposals, SAM 2.1 crop masks, saved contact-sheet judgments, exchange publication and binary-mask/decision validation. Invocation is in `pipeline/v3/lane1/README.md`.
- `pipeline/v3/lane6/`: prepares warm-pane and vision-box/SAM2.1 masks, runs masked RE-005 A / GPT B / lamp C edits, scores and selects regions, exports review crops, and exposes `windows.py::fix_windows` for the v3 Fraser lane6 exchange.
- `pipeline/v3/lane3/`: reusable audited GPT generator, crop planner, keep-clipped scoring and native-scale blind review. See its README for the lane 5 API.
- `pipeline/v3/lane2/scene.py`, `evidence.py`, `solids.py`, `vehicle_overlap.py`, `verify.py`: fixture/paint exchange renderer, candidate passes, SAM 2.1 proposals, vehicle-envelope exclusion, and source/format/corral verification.

## Last 10 Changes

- RE-041: rebuilt round-2 placement from the documented method, added the placement-only CLI, and delivered Fraser placement diagnostics. See private `RE-041/report.md` for the benchmark gap and review holds.
- RE-040: added the photo-first camera and lattice route, with private Fraser confidence overlays and a ledger for clipped or ambiguous geometry. See private `RE-040/report.md`.
- RE-039: reference-backed lines default to whole templates, county-first capture, named landmark/paint observations and an explicit skip ledger. Fraser remains review-only; see private `RE-039/report.md`.
- RE-038: added the overhead-backed lines runner and public county fallback. Fraser review outputs use overhead counts where V1 supplies row anchors; the held-out registration missed the 0.5-ft gate and coverage remains incomplete.
- RE-037: produced a private Fraser two-finish restripe review and generalized the per-photo wipe, registration, layout, render and judge entry points. The Fraser report records registration and visual holds.
- RE-036: added the sector judge with a Fraser replay of map, line, fine and wide candidates. See the private RE-036 report for the per-sector and redo outcomes.
- RE-035: built a photo-only lot outline pipeline with a color map, native lines, GPT grid traces and per-stretch certification.
- RE-034: Fraser review candidate on frozen RE-033 with a traced pavement boundary, local clear patches, source ground-feature replay, and inspector v3. See the private report for open visual and exact-containment gates.
- RE-033: ranked L2 defects and rendered ten localized repair layers. Exam reached 7/10 in the top 20 and 9/10 among serious flags. Exact containment and signs passed; residual fragments and other serious flags hold the image for review.
- RE-032: added native defect inspection, answer-key scoring, and reversible Fraser repair. The L2 exam reached 9/10 regions; D4 and false-flag volume remain open.
- RE-030: four native Fraser review builds and verified grouped PSD delivered; containment and open-lot LISTING fidelity passed. Native vehicle, paint, fixture and seam defects still block publication. See private `RE-030/report.md`.

## Earlier Changes

- RE-031: built A, L1 and L2 from frozen V1 with source condition restored in separate layers. Zero changes outside the lot and in all five sign crops; visual release remains held. See private `RE-031/report.md`.
- RE-029: delivered both Fraser layer stacks and seven private sheets. Outside-mask and sign checks passed; vehicle remnants and fixture/paint defects block publication. See private `RE-029/report.md`.
- RE-027: compared Fraser fill methods against the frozen yardstick, clone detection, held-out texture scoring and blind vision. See private `RE-027/report.md`.
- RE-028: aligned and checked five Fraser whole-lot clean plates. A2 is the recommended base for detail transfer; B2 led blind review. See private `RE-028/report.md`.
- RE-026: reproduced the fake-hole audit ranking and passed both paint targets at both site 1 sizes. Center-row review has two flagged mandatory removals and eleven vehicles kept.
- RE-025: published Fraser correction round 1 in private `RE-025/`. Exact graded-V1 containment and kept-pixel checks passed; unresolved local defects remain boxed for Berj.
- RE-024: published Fraser review composite and audit in private `RE-024/`. Repainted center rows, dry-filled Savvy foreground, restored known keep pixels; aerial validation and native seam gates did not pass.
- RE-023: delivered a 29-ID aggressive, no-LaMa cleanup draft and blinded hand-edit comparison. All 13 clusters used best-effort candidates; none passed every gate. See private `RE-023/report.md`.
- RE-022: delivered Fraser satellite overlay and two-pass clean-slate review in the private `RE-022/` exchange. Center/truck removals failed native review and were restored in the selected composite. The attempted restripe remains available for comparison.
- RE-021: added `lotmodel`, stage-7 mask containment, and a native endpoint comparison CLI. The reference fit pass improved manual geometric matches from 5 to 13 of 104; a fixed-layout automatic replay improved from 0 to 2. Visual acceptance remains open; see private `RE-021/report.md`.
- RE-020: delivered typed source paint, fitted row/zone review, V1 drift and native crops under private `v3/fraser/round3/skeleton_v2/`. See `RE-020/report.md` for coverage, calibration and truck-hatch blockers.
- RE-019: delivered three Fraser review overlays to Berj's Mac and private `v3/fraser/round3/`. The 60-ID ledger proposes 8 removals, 2 conditional removals and 50 keeps. See private `RE-019/report.md` for fit residuals and the unresolved #65 hatch.
- RE-018: Fraser run-02 applies the round-two baseline to the full removal cohort on frozen V1. The round-two `all` entry point writes to private `v3/fraser/run-02`; see private `RE-018/report.md` for the worst-first review and results.
- RE-017: Fraser round-2 review inventory has 59 removals and one fixed corral. `pipeline/v3/lane1/round2.py`, `round2/` (under `pipeline/v3/`), `checks_v2/` and `lane5/round2.py` build instance outlines, protection/overlay, ranking and layered best-effort assembly on V1. The three-car smoke passed containment; no fill won blind review. See private RE-017/report.md before running the full lot.
- `RE-012`: published review-only Fraser keep and paint maps, including unobstructed #36 corral traces. Verified zero overlap with lane 1 vehicle envelopes outside reviewed pole cores; paint continuation is disabled. See private RE-012/report.md.
- `RE-013`: published 79 registered clean plates and 435 contained scores spanning all 41 legacy targets. Marked-area prompts led blind review; no legacy candidate passed both numeric and visual checks. The lane-1 removal subset has a separate rescore. Details: private RE-013/report.md.
- `RE-011`: Fraser v3 lot polygon, numbered detector inventory, generous body/shadow envelopes and Berj car-rule decisions; evidence and measured results in private RE-011/report.md.
- RE-016: completed Fraser run-01 with a fresh blind-selected daylight base and medium weather grade. Zero approved removals or window edits. Locked containment/scorecard and layered PSD audit passed. Mac transfer timed out; package remains in the private exchange.

- `RE-010`: published the exchange contract and 41 stand-in masks. The eight-file check lock verifies; the residual screen rejected 75 historical bad fills and the +40 seam. V1 scores 427.113 sharpness / 0.888971 edge correlation.

- `RE-014`: implemented Fraser v3 local fills and conservative markings repair, with native-size private review under `v3/fraser/lane4` and scores in `RE-014/report.md`.
- `RE-015`: generated 57,627 window, 12,723 glass and 14,865 lamp mask pixels from RE-007 warm SAM seeds, Codex glass boxes and SAM2.1; used lane2 keep after it appeared; ran five verbatim GPT crop generations plus masked A/C, blind region selection and locked lane0 identity/scorecard checks. V1 and fresh-base lane5-call smokes passed containment. Output/crops/QA in the private RE-015 report; faint lamp color remains.
- `RE-009`: ran 22 private A patch attempts and six verbatim-prompt Codex clean plates covering all 41 remove items, with two vision reviews. Registered plates improve interior fill but clipped/protected body edges leave ghosts; no A/B removal approved. Automated review's sole B pass (#36) erased a cart-corral sign/posts/cables and was rejected on direct inspection. Revised local ghost gate passes real-asphalt positive and rejects seam negative controls. Lossless final equals V1, source hashes unchanged; comparison, 2048 preview and A folder delivered to Berj's Mac. Details/re-run commands: private RE-009/report.md.
- `RE-008`: reused aligned old V1 and unchanged RE-007 detections/decisions for a zero-GPT patch/LaMa run (208.4s). All 41 removals retained: 9 protection/containment blocks, 8 numeric failures, 24 visibly bad fills. Final master equals V1; requested JPGs plus attempted-fill review delivered to Berj's Mac `~/Downloads/Ourlian_RE-008/`. Report and task-local re-run commands are in the private RE-008 shared folder. RE-007 closure refused due to another session's ownership.
- `RE-005`: replaced Gaussian luminance-only finishing with original-guided Lab detail transfer and removed rectangle restoration/220 px feather; installed and ran Mask2Former ADE20K, created comparison sheets, and documented that semantic window/sign/lamp detections and targeted crop generations remain inadequate/unimplemented. Outputs are review-only in the RE-005 shared folder.
- `RE-004`: added luminance-only finishing, answer-key/PSD zone restoration, default bounded warm-pixel dimming, Codex imagegen CLI orchestration, distortion and review packaging. Residual lights and a foreground tonal transition remain; see the task-folder report.
- `RE-001`: added the image comparison helpers and ran Fraser Plaza A/B/C1/C2/C3 and Stage 2 experiments. Results, raw outputs, generation receipts, blind sheet and report are in the RE-001 task folder. Paired-tile checker was blocked by the configured GPT proxy timing out; generated variants show fidelity artifacts and are not production-approved.
- `RE-002`: added Lab detail-transfer finishing, coarse sky blend, reference grade, reusable finishing CLI, and Fraser V1/V2 comparison/QA package. Vehicle removal and autonomous generation remain blocked; full report and review assets are in the RE-002 shared task folder.
- `CT-059`: tested GPT-5.4 proxy image-output capability; chat completions returned only text with a sandbox image reference, while `/images/edits` and `/images/generations` returned 404.
- `CT-039`: scaffolded the repository with README, STATUS, agent prompts, edit schema, setup guide, `.gitignore`, and bootstrap script for GIMP MCP worker setup.

## Known Issues

- RE-040 passes the selected photo-only camera invariants; Fraser’s aerial pairing, red proposals and clipped stalls/markings still require visual correction. See private `RE-040/report.md`.
- RE-039's Fraser whole-template placement withheld most areas. The audit did not establish a complete current overhead stall/zone survey or pass global registration.
- RE-038's automatic aerial detector produces candidate streaks, not a complete marking survey. Missing native row anchors or poor held-out registration keep placements unresolved. The Fraser review is not production-approved.
- The sector judge's outline redo requires an RTrees-enabled OpenCV (`cv2.ml`); it was exercised with OpenCV 4.13. Model votes are review evidence, not property or release certification.
- RE-035 certificates describe visible edge evidence, not property ownership or release approval. The rear drive needs parcel verification; no second property photo was available for generalization testing.
- RE-033 remains review-only: inspector v2 still over-flags and does not certify a clear lot. Native building silhouettes, fixture masks, and exact wire continuation need review before hands-off release.
- RE-032 remains review-only: crossing objects fall back when curb/building geometry is unsupported, and inspector flags still need visual adjudication.
- RE-031 is review-only: exact sign and lot-boundary pixel checks do not clear clipped cars, residual markings, or misregistered fixtures. The condition overlay is an automatic candidate map and needs manual correction.
- RE-030 is review-only: all four variants fail the frozen cutout yardstick, no hidden paint track cleared dual-stub support, and clipped vehicles, curb/wire discontinuities and corral gaps remain.
- RE-029 is review-only: Savvy projects across the lot boundary, fixture traces are incomplete, no listing paint track passed dual-stub evidence, and neither version passed the cutout yardstick.
- RE-028 plates are review-only. All have sign drift and soft pavement; the C outputs also removed a fixed lamp. A2 needs V1 fixture/detail restoration and residual pavement cleanup.
- RE-027 is review-only. Complete hidden structure of real Fraser removals could not be certified from visible stubs.
- RE-026 is review-only: no fake-hole candidate passed every gate. The truck edit still shows its outline, shadow mismatch, and incomplete wire and hatch transfer. See private `RE-026/report.md`.
- RE-025 is review-only: hidden paint/hatch geometry, several local fill gates, and the two #70 alternatives were not released.
- RE-024 is review-only: Esri registration was not validated at the requested sub-foot threshold, nine slots remain unresolved, and seams remain.
- RE-023 is review-only: hard seam/rim gates failed, native center/truck crops still show fixture and paint residues, and the inherited Esri fit does not resolve every line.
- RE-021 is not a complete Fraser paint survey. The hands-off layout still misses several half-rows and some protect paint. Stage 7 was verified on synthetic paint containment, not a production accepted-removal cohort. The round-2 baseline runner remains separate.
- RE-020 is review-only: the ground calibration uses an assumed 9 ft source anchor, and full-lot typing, hidden extents and ADA measurements are still incomplete.
- RE-019's ground plane and two-reference sun fit are provisional; dashed line hypotheses are for review only. Worn, fully hidden or ambiguous paint (including #65 hatch continuity) remains unresolved.
- RE-012 coverage is partial: untraced fixture and paint pixels are not clearance for edits. Keep #36 under explicit native review; do not reconstruct paint from tentative row spacing.
- RE-013's full crops are diagnostic fill sources; no tested candidate cleared the residual screen. Lane 5 must use the current lane-1 authorization and keep mask rather than the legacy diagnostic cohort.
- Fraser v3 stand-ins are approximate; the residual screen does not authorize edits on permanent geometry. Require native review, especially at the cart corral.

- RE-009 confirms the supplied permanent/paint/condition masks have incomplete and false-positive coverage around vehicles: body highlight/shadow fragments survive subtraction, while an unmasked cart-corral sign can disappear. SIFT registration succeeds (0.883–0.922 inliers), and calibrated keyed-zone compliance can still pass visibly invalid masked clean-plate candidates. The new ghost thresholds are local screening controls, not broadly validated detection.
- RE-008 confirms RE-007 numeric ghost checks can pass obvious vehicle fragments and polygonal patch seams; local crop review rejected all 9 numerically passing groups. The final RE-008 JPGs therefore contain zero removals. Existing cleanup CLI has mandatory GPT fallbacks/QA and no offline flag; RE-008 bypasses only those blocks in a private task-local launcher, leaving repository cleanup code unchanged.
- RE-015 initially observed broad false-positive overlap in lane0 stand-in; lane2's published keep map arrived mid-run and is now used for final masks. Final lane0 checks show zero changes outside masks and zero changed lane2 keep pixels; final visual QA still marks fine pane/frame details for review and observes a faint remaining field-lamp cast.
- `maorcc/gimp-mcp` upstream docs still describe a plugin-started server from inside GIMP rather than a clearly documented unattended private headless worker flow.
- The scaffold intentionally does not run GIMP or validate the MCP bridge yet because that is outside this task's scope.
- WSL currently exposes `gimp 2.10.36`, not GIMP 3.x, and both tested MCP bridges require `Gimp 3.0` bindings.
- The fallback bridge also depends on `python-fu-eval`, which was not available in the tested GIMP 2.10 batch path.
- The `100.95.20.98:4096` GPT vision proxy timed out during RE-001; the requested automated tile-by-tile checker remains unverified. Manual preview scores are recorded as provisional only.
- Codex image generation returned 1449×1085/1086 for the full image and tile calls, below the 5280×3956 source. Upscaling and masking were required; sign text, markings, and details still drifted in candidate outputs.
- RE-004 protection uses answer-key and PSD bounding boxes, not semantic segmentation. The warm-light pass is an HSV threshold heuristic, and the candidate still shows residual lights and a foreground tonal boundary. Require full-resolution human review before delivery.
