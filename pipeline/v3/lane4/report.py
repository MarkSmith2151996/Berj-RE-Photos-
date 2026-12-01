"""Build the private task report from measured receipts and reviewed native sheets."""
import json

from experiment import OUT, SHARED


def read_json(path):
    return json.loads(path.read_text())


def fmt(data):
    if not data or 'leftover' not in data:
        return f"blocked: {data.get('reason', 'no generated candidate') if data else 'missing candidate'}"
    d = data['leftover']
    identity = data['identity']['status']
    if 'reason' in d:
        return f"{identity} / {d['status']}: {d['reason']} (ring {d['ring_pixels']})"
    return (f"{identity} / {d['status']}; {d['largest_component_px']}, {d['low_band_abs_p95']:.2f}, "
            f"{d['abs_lab_l_delta']:.2f}, {d['seam_gradient_ratio']:.2f}, {d['grain_ratio']:.2f}")


def main():
    bench = OUT/'benchmark'
    result = read_json(bench/'scores.json')
    run = read_json(bench/'run.json')
    mark = read_json(OUT/'markings/markings_changes.json')
    controls = read_json(OUT/'markings/controls.json')
    source = '../v3/fraser/lane4'
    rows = result['items']
    identity = {m: sum(r['case'].isdigit() and r['methods'].get(m,{}).get('identity',{}).get('status')=='pass'
                       for r in rows) for m in ('lama','patch')}
    report = [
        '# RE-014 — Fraser local fills and markings repair',
        '',
        '**Result: review candidates only. Keep frozen V1 for client delivery.**',
        '',
        f"Lane-0 leftover verdicts (individual items): LaMa `{result['counts']['lama']}`; patch `{result['counts']['patch']}`. "
        f"Generated individual candidates with passing identity: `{identity}`. "
        f"Lane-0 check lock: **{result['lock']}**. V1 and original SHA-256 unchanged: `{run['source_hashes_unchanged']}`. "
        f"GPT calls for lane 4: `{run['gpt_calls']}`. Subprocess failures: `{run['subprocess_failures']}`.",
        '',
        f"[Scores]({source}/benchmark/scores.json) · [Source and masks]({source}/benchmark/inputs.json) · "
        f"[Run receipt]({source}/benchmark/run.json) · [Lock receipt]({source}/benchmark/lock/metrics.json)",
        '',
        '## Method and limits',
        '',
        '- LaMa runs from the cached CPU TorchScript model at native size. A robust BGR ring fit corrects local colour and tone, and selected nearby asphalt supplies high-frequency grain. The patch variant quilts same-depth asphalt residuals onto the same ring trend. Both use a five-pixel inward feather and leave every pixel outside the supplied edit mask byte-identical.',
        '- The experiment was pinned to the lane-0 stand-in at start. The older ADE road labels limit the ring and donor pixels; they do not authorize removal. The check reads the full grown envelope, including protected holes. Scores do not establish that the mask contains only temporary objects.',
        '- No `seamlessClone`. The lane-local implementation adapts the previous Berj exemplar selection and quilting; the legacy code is untouched.',
        '',
        '## Native-scale visual review',
        '',
        f'- [#21]({source}/benchmark/21/native-sheet.png): both fills remove the main body but retain a dark lower rim and a recognizable footprint.',
        f'- [#36]({source}/benchmark/36/native-sheet.png): diagnostic rejection. The stand-in does not protect the cart-corral sign, posts and cables. A passing identity check against the incomplete keep mask would not clear this veto.',
        f'- [#50]({source}/benchmark/50/native-sheet.png): in the patch candidate a wheel and dark fragments remain beside the west hatch. The markings stage holds the hatch because the far ends are not verified.',
        f'- [#27 + #28]({source}/benchmark/pair-27-28/native-sheet.png) and [row #26–#31]({source}/benchmark/row-26-31/native-sheet.png): the patch candidates retain yellow body fragments and dark rims; neither sheet supports a clean row.',
        f'- [#74]({source}/benchmark/74/before.png): pole and wires obscure the target. Neither method had sufficient eligible comparison pavement; the scored fallback is unedited V1.',
        '',
        '## Per-item scores',
        '',
        'Each cell: identity / leftover; largest residual component (px), low-band residual p95, absolute Lab-L delta, seam ratio, grain ratio. Lower is better for the first four residual metrics; grain is a ratio against the ring, with 1 as the target. Per-check JSON is retained alongside each crop.',
        '',
        '| Case | LaMa | Patch |', '|---|---|---|',
    ]
    for r in rows:
        report.append(f"| {r['case']} | {fmt(r['methods'].get('lama'))} | {fmt(r['methods'].get('patch'))} |")
    pub = OUT/'published/scores.json'
    if pub.exists():
        latest = read_json(pub)
        report.extend(['','## Published lane-1 cohort', '',
            f"Lane 1 published {len(latest['items'])} remove decisions after the original benchmark. They were replayed with the lane-2 keep mask plus all lane-1 keep/flag masks. {latest['counts']}. [Scores]({source}/published/scores.json) · [Inputs]({source}/published/inputs.json).",'',
            '| Case | LaMa | Patch |', '|---|---|---|'])
        for r in latest['items']:
            report.append(f"| {r['case']} | {fmt(r['methods'].get('lama'))} | {fmt(r['methods'].get('patch'))} |")
    report.extend(['','## Markings', '', f"Evidence: `{mark['evidence']}`. The six native-scale Fraser reviews yielded **{len(mark['changes'])}** drawn segments. Unverified proposals are retained as flags. The lane-2 keep mask wins in these previews; the fill scores above retain their separately pinned stand-in provenance.",
                   '',f"[Markings changes, proposals, flags, and source pixels]({source}/markings/markings_changes.json)", '',
                   '| Fraser case | Drawn | Flag count |', '|---|---:|---:|'])
    for r in mark['cases']:
        k=r['case']; report.append(f"| [{k}]({source}/markings/fraser-{k}.png) | {r['draws']} | {r['flags']} |")
    report.extend(['', f"Overlap with the reviewed accessible and hatch **bounding boxes**: `{mark['zone_bbox_overlaps']}`. The accessible bay did not intersect a tested mask in this ROI; the west hatch overlaps #50. Bounding boxes do not certify actual paint overlap. A colour/edge candidate without supported rectified geometry remains unchanged.",
                   '', 'Controls below test known occlusions, independent of Fraser approval. Paint is copied pixel-for-pixel from visible source strips. The audit records source and destination coordinates for every drawn pixel.', '', '| Control | Draws | Flags |', '|---|---:|---:|'])
    for c in controls:
        k=c['case']; report.append(f"| [{k}]({source}/markings/control-{k}.png) | {len(c['changes'])} | {len(c['flags'])} |")
    report.extend(['', '### Fraser flags', ''])
    report.extend(f"- {f.get('id')}: {f['reason']}" for f in mark['flags'])
    report.extend(['','## Reproduce', '', 'From the repo with the specified thread share and private exchange mounted:', '', '```sh',
        'nice -n 10 run-capped 6G .venv/bin/python -B pipeline/v3/lane4/experiment.py',
        'OPENBLAS_NUM_THREADS=1 nice -n 10 run-capped 6G .venv/bin/python -B pipeline/v3/lane4/score.py',
        'OPENBLAS_NUM_THREADS=1 nice -n 10 run-capped 6G .venv/bin/python -B pipeline/v3/lane4/repair_review.py', '```', ''])
    (SHARED/'RE-014/report.md').write_text('\n'.join(report))


if __name__ == '__main__':
    main()
