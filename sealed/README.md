# Sealed photo-editing workspace

A Claude Code session edits one photo with a cleaned copy of our tools and can see nothing else on the PC. It has no built-in tools. Its only tools run inside a container with no network that holds the job folder and the kit. Built for RE-126.

## Use

```bash
cd /home/dev/projects/Berj-RE-Photos-
python3 -m sealed start PHOTO --type "shopping plaza" --address "..." --account NAME --hours 6 --dollars 80 --pictures 25 --looks 60
python3 -m sealed resume JOB            # after a stop or a kill; --hours and --dollars set new totals
python3 -m sealed inspect JOB           # an inspector round by hand (the editor asks for its own; two in all)
python3 -m sealed grade JOB             # only after hand-over, and only when the anchor grades are filled in
```

`--account` has no default. Jobs live in `/mnt/e/sealed-photo/jobs/<time>/`: `job/` is all the editor sees; `private/` holds the photo's own copy, `state.json` (time, tokens, list-price cost, pictures, looks, requests, per session), full session streams, GPT calls, reviews and grades.

A job ends by itself on: hand-over, a limit, a tool list that is not the expected one, an API key or paid overage (`isUsingOverage`), a plan limit, a changed login, or four stops without a hand-over.

## Parts

| File | What |
|---|---|
| `__main__.py`, `session.py`, `box.py`, `desk.py` | launcher, Claude session and cost meter, container and safe file access, picture desk |
| `codex-view.sh` | the private view of the disk GPT runs in |
| `image/` | container recipe and the tool server (`docker build -t sealed-photo:1 sealed/image`; copy `yolo11x-seg.pt` and the Resynthesizer plug-in there first) |
| `build_kit.py`, `kit_src/` | builds the kit from `pipeline/`: `.venv/bin/python -m sealed.build_kit`. `rules.py` lists what is taken out or changed; a scan for names, task numbers, coordinates and host paths must come back empty |
| `prompts/` | the editor's and the reviewers' instructions, word for word from the task |
| `anchors.py` | the anchor sheet; grades go in `/mnt/e/sealed-photo/anchors/grades.json` |
| `prices.json` | list prices, read from both price pages on 2026-12-25 |
| `proof/` | made-up scene, inside/outside comparison of every tool, escape attempts, desk attacks, the knowledge question, unit tests |

After a pipeline change: rebuild the kit, read what changed in it (the scan cannot recognise a description of one photo), run `proof/`.
