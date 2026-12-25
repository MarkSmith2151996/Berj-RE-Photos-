# Kit

The client's photo is `original.*` (use its real name in the commands below); it cannot be written. Run everything from the job folder; `kit/` is read-only and on the Python path. Work in `work/` (kept) or `/tmp` (fast, in memory, about 5 GB, lost on a restart). There is no network. `python` has NumPy, OpenCV 5 with contrib, SciPy, Pillow, Shapely, PyTorch and Ultralytics. `$FRONT_ML_PYTHON` is a second Python with OpenCV 4.13 (`cv2.ml`). GIMP 2.10 (`gimp-console`), `tesseract` and `exiftool` are installed. `--help` works on every command. For work longer than a minute or two, use a background job.

These tools are helpers, not a recipe. Their settings were chosen on other photos, so check each result against the original. Writing your own script in `work/` is always fine.

## Checking: `kit/check`

| Command | Does |
|---|---|
| `kit/check tiles` | writes `tiles.txt` and the checklist `ledger.json` (already done at the start) |
| `kit/check mark T01,T02 6,7 corrected` | fills cells; `all` works for tiles or categories; `unresolved` and `not applicable` need `--why "..."` |
| `kit/check blanks` | lists the blank cells |
| `kit/check card X0,Y0,X1,Y1 --before A --after B --scale 3` | original, before and after side by side, in `cards/` |
| `kit/check save PICTURE "note" --accept` | next numbered file in `versions/`; `--accept` also writes `accepted.txt`. `kit/check accept versions/003.png` goes back |
| `kit/check removed NAME MASK.png PICTURE` | lists a removed thing, so later passes can check that it stays gone. PICTURE is a version in which it is already gone. Each separate patch of the mask is checked on its own |
| `kit/check settle NAME X,Y "why"` | a false alarm you have looked at, for example repainted lines inside the mask; it is listed with the hand-over |
| `kit/check pass NEW.png ALLOWED.png` | after each pass: nothing changed outside the allowed mask, nothing removed came back. Parts: `outside`, `returned` |
| `kit/check finish` | the hand-over check. It wants `final.png` (the accepted version), `final.jpg`, `replay.sh`, `changes.md`, `inferred.md`, `unresolved.md` and no blank cell. `replay.sh` gets the path to write as its first argument |

Masks are pictures of the photo's exact size; anything above 0 counts.

## Asking: `kit/ask`

| Command | Does |
|---|---|
| `kit/ask picture OUT.png "prompt" IMAGE...` | one generated picture (about 1 to 3 minutes, so give `run` a `timeout_s` of 600 or use a background job). It comes back smaller and slightly shifted: line it up with `register` below |
| `kit/ask look "question" IMAGE...` | a second model answers in text (about 20 s). `--effort medium` for harder questions |
| `kit/ask inspect versions/005.png` | an inspector (several minutes; run it in a background job, or repeat `kit/ask wait FOLDER`) |
| `kit/ask overhead` | an overhead view, where the job has one |

Each request counts, also when a tool below makes it. `usage.json` shows what is used.

## Editing tools

| For | Call | Notes |
|---|---|---|
| Light | `python -m pipeline.v3.front --photo original.jpg --out work/front --stages photo,daylight` | 1 picture; allow it 600 s. `--option daylight_recipe=lights` also turns lamps off. Result `01-daylight/daylight.png`: the original's detail with new light |
| Light, by hand | `from pipeline.process_outputs import register`; `from pipeline.finish_v2 import finish` | `register(photo, generated, out)`, then `finish(photo, registered, photo, out, grade_strength=0, sky_structure=True)` |
| Finding vehicles and people | the same front command with `--stages detect` | `03-masks/detections.json` and `bodies_all.png`. Needs the daylight stage. Weights: `/opt/models/yolo11x-seg.pt` |
| Lot outline | `--stages outline --option skip_sector_judge=1 --option outline_trace_cap=6` | 1 picture and about 10 to 15 looks. Or draw the lot yourself, which is often quicker |
| Masks, clearing, condition | `--stages masks,clear,condition` | needs the outline; 1 picture for each cleared tile (`--option clear_max_tiles=4`). `05-condition/master.png` is the emptied lot |
| Filling a hole | `python -m pipeline.v3.toolbox init R.jsonl BASE.png`, then `apply R.jsonl select '{"polygons":[[[x,y],...]],"feather":1.2}'`, then `apply R.jsonl heal '{"ring":48}'` or `clone '{"offset":[dx,dy]}'`, then `apply R.jsonl export '{"output":"out.png"}'` | edits stay inside the selection; every step is on record and can be replayed. `adjust` changes levels, curves and color inside a selection |
| Taking paint off | `from pipeline.v3.lines.wipe import wipe` | see its arguments; takes the picture and masks |
| Slab route | `python -m pipeline.v3.slab --help` | another way to empty and clean a lot; `--max-generations`, `--review-calls` set its requests |
| Camera and ground | `camera.json`: `{"placement": {"ground_to_photo": [3 x 3, feet to photo pixels], "camera": {"focal_px": ...}}}` | make it from four or more ground points whose real spacing you know or can assume (one stall is often about 9 ft wide) |
| Finding striped zones | `python -m pipeline.v3.lines.autotrace --box X0 Y0 X1 Y1 --photo P --camera camera.json --out work/z1` | the box is in ground feet; measures yellow and blue hatching from the paint, not white |
| Painting | `python -m pipeline.v3.lines.natural render --marks marks.json --slab CLEAN.png --photo original.jpg --camera camera.json --lot lot.png --out work/paint` | draws marks at true width with soft edges and light wear, behind objects (`--objects`), never on `--hard`. Writes the paint as its own layer |
| Marks file | `{"ground_to_photo": [...], "marks": [{"id":"a1","kind":"line","color":"yellow","pts":[[x,y],[x,y]],"group":"a"}]}` | feet on the ground; kinds `line`, `stripe`, `outline`, `fill` (closed shape), `symbol` (`center`, `heading_deg`, `size_ft`); colors `yellow`, `blue`, `white` |

The line tools that need an overhead trace (`lines.magnet`, `lines.onetoone`, `lines.loop.run`, `lines.finish.run`, `lines.from_front`) also run on a trace you write yourself; read the code first. Long GPT working sessions, which a few of them can start, do not exist here.

Color is never assumed: measure each line's paint in the original.
