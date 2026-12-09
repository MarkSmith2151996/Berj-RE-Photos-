"""ChatGPT-login image generation with verbatim tool-call audit and cached receipts."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

RECIPE_A = "Edit image 1 (original Fraser Plaza photo). Image 2 is a reference ONLY for blue sky and soft puffy cumulus; do not copy its physical features. Convert dusk to natural neutral daylight with a blue sky and soft cumulus. Preserve the exact original composition and all physical details: every building, sign, logo and text, parking line colors and layout, all poles and wires, trees, school and playground, all cars, the green truck, pavement stains, and every other feature in its original position. Do not remove or add objects, crop, zoom, or change viewpoint. Photorealistic daylight conversion only."
RECIPE_B = RECIPE_A.replace("Photorealistic daylight conversion only.", "All interior and exterior lights are off; storefront and window glass is dark neutral gray with faint sky reflections; no pink, orange or sunset tint anywhere. Photorealistic daylight conversion only.")
# The V1 instruction for any property photo: no property name and no property-specific objects.
RECIPE_GENERAL = "Edit image 1 (the original property photo). Image 2 is a reference ONLY for blue sky and soft puffy cumulus; do not copy its physical features. Convert dusk to natural neutral daylight with a blue sky and soft cumulus. Preserve the exact original composition and all physical details: every building, sign, logo and text, parking lines, poles, wires, trees, vehicles, people and pavement marks, and every other feature in its original position. Do not remove or add objects, crop, zoom, or change viewpoint. Photorealistic daylight conversion only."
# The same instruction for a photo taken with the lamps lit: lights off, no glow left, season kept.
RECIPE_GENERAL_LIGHTS = RECIPE_GENERAL.replace("Photorealistic daylight conversion only.", "All interior and exterior lights are off, with no light pools or warm glow left on pavement, walls, windows or roofs, and no pink, orange or sunset tint anywhere. Keep the season as photographed: foliage colours and bare branches stay as they are. Photorealistic daylight conversion only.")
CLEANUP_PROMPT = "Remove only the outlined vehicles/people and their shadows. Fill with plain asphalt matching the surrounding pavement and continue the existing parking stall lines. Change nothing outside the outlines."


def accounting(out: Path) -> dict:
    """Count actual retained tool-call receipts, including unused setup trials."""
    result={"base_calls":0,"crop_calls":0,"sessions":[],"calls_by_session":{},"basis":"all retained task receipts, including setup trials"}
    for path in sorted(out.rglob("*.receipt.json")):
        record=json.loads(path.read_text())
        calls=record.get("tool_calls",[])
        if not calls:continue
        key="base_calls" if path.parent.name=="generations" else "crop_calls"
        result[key]+=len(calls);result["sessions"].append(record.get("session_id"))
        session=record.get("session_id")
        result["calls_by_session"][session]=result["calls_by_session"].get(session,0)+len(calls)
    result["total_imagegen_calls"]=result["base_calls"]+result["crop_calls"]
    return result


def call(images: list[Path], prompt: str, dest: Path, *, vision: bool = False,
         timeout: int = 900) -> dict:
    """One CLI session; accept generations only after auditing actual tool arguments."""
    dest = dest.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    receipt = dest.with_suffix(".receipt.json")
    digest = hashlib.sha256((prompt + str([str(p.resolve()) for p in images])).encode()).hexdigest()
    if receipt.exists() and dest.exists():
        cached = json.loads(receipt.read_text())
        if cached.get("request_sha256") == digest and cached.get("accepted"):
            return cached
    args = {"referenced_image_paths": [str(p.resolve()) for p in images], "prompt": prompt}
    instruction = (prompt if vision else
                   "Execute exactly ONE built-in image generation call, with precisely these JSON arguments. "
                   "Do not reword, prefix, suffix, summarize, or otherwise alter the prompt or images. "
                   "The exact JavaScript is: const r = await tools.image_gen__imagegen(" + json.dumps(args) + "); generatedImage(r); "
                   "Copy the resulting generated image file unchanged to " + str(dest) + ". "
                   "Use only the built-in tool, never any paid API or API-key fallback. Do not edit project files. "
                   "Report its source path and stop.")
    cmd = ["codex", "exec", "--json", "--color", "never", "-s", "workspace-write",
           "--add-dir", str(dest.parent), "-c", "model_reasoning_effort=\"medium\"",
           "-o", str(dest if vision else dest.with_suffix(".message.txt")), instruction]
    for image in images:
        cmd += ["-i", str(image.resolve())]
    env = os.environ.copy()
    env.pop("OPENAI_API_KEY", None)
    started = time.time()
    error = None
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        stdout, stderr, code = proc.stdout, proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = (exc.stdout or b"").decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr, code, error = "CLI timeout", -1, "CLI timeout"
    dest.with_suffix(".events.jsonl").write_text(stdout)
    dest.with_suffix(".stderr.txt").write_text(stderr)
    session = None
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
            session = event.get("thread_id", session)
        except ValueError:
            pass
    tool_calls = []
    log = next(Path.home().joinpath(".codex/sessions").rglob(f"*{session}.jsonl"), None) if session else None
    if log:
        for line in log.open():
            item = json.loads(line).get("payload", {})
            if item.get("type") not in ("custom_tool_call", "function_call"):
                continue
            raw = item.get("input", item.get("arguments", ""))
            if "image_gen__imagegen" not in raw and "imagegen" not in item.get("name", ""):
                continue
            match = re.search(r'["\']?prompt["\']?\s*:\s*("(?:\\.|[^"\\])*")', raw)
            actual = json.loads(match[1]) if match else None
            refs = re.search(r'["\']?referenced_image_paths["\']?\s*:\s*(\[[^\]]*\])', raw)
            actual_refs = json.loads(refs[1]) if refs else None
            tool_calls.append({"prompt": actual, "images": actual_refs, "raw": raw,
                               "verbatim": actual == prompt and actual_refs == args["referenced_image_paths"]})
    accepted = dest.exists() and code == 0 and (vision or (len(tool_calls) == 1 and tool_calls[0]["verbatim"]))
    result = {"session_id": session, "session_log": str(log), "request_sha256": digest,
              "seconds": time.time()-started, "exit_code": code, "tool_calls": tool_calls,
              "accepted": accepted, "error": error, "output": str(dest)}
    receipt.write_text(json.dumps(result, indent=2))
    return result


def batch(original: Path, reference: Path, out: Path, start: int, count: int, workers: int) -> list[dict]:
    jobs = [(recipe, i) for i in range(start, start+count) for recipe in ("A", "B")]
    def one(job: tuple[str, int]) -> dict:
        recipe, index = job
        return call([original, reference], RECIPE_A if recipe == "A" else RECIPE_B,
                    out / f"{recipe}-{index:02}.png")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, jobs))
    (out/f"batch-{start:02}.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("original", type=Path); p.add_argument("reference", type=Path); p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, default=1); p.add_argument("--count", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    print(json.dumps(batch(a.original, a.reference, a.out, a.start, a.count, a.workers), indent=2))
