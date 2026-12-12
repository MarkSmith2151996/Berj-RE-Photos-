"""Controls for containment, object order and exact rollback."""

from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np
import pytest

from pipeline.v3.slab import common as c, plan


def test_plan_binds_both_files(tmp_path):
    source, base, path = [tmp_path / p for p in ('source', 'base', 'plan.json')]
    source.write_bytes(b'original')
    base.write_bytes(b'daylight')
    c.dump(path, dict(pass_='B', source_sha256=c.sha(source), target_sha256=c.sha(base), size=[320,160], findings=[]) |
           {'pass':'B'})
    assert plan.read(path, source, base, (160,320))['findings'] == []
    base.write_bytes(b'different crop')
    with pytest.raises(ValueError, match='exact original and daylight'):
        plan.read(path, source, base, (160,320))


def test_touching_members_ordered_and_capped():
    owners = np.zeros((65,700), np.uint16)
    rows = []
    for i in range(4):
        x = 12 + 12*i
        owners[10:30+i, x:x+12] = i+1
        rows.append(dict(id=str(i+1), owner=i+1, box=[x,10,x+12,30+i], shape='vehicle', where='lot', frontage=True))
    groups = plan.ordered_groups(rows, owners, c.Units(700))
    assert [[r['id'] for r in g] for g in groups] == [['4','3'], ['2','1']]


def test_repair_sees_preceding_accept_and_rolls_back_failed_object(tmp_path):
    shape = 220, 320
    base = np.full(shape + (3,), 130, np.uint8)
    labels = np.zeros(shape, np.uint16)
    labels[105:130, 90:113] = 1
    labels[79:102, 98:123] = 2
    base[labels == 1] = [20, 20, 210]
    base[labels == 2] = [210, 20, 20]
    lot = np.ones(shape, bool)
    root = tmp_path/'work/plan'
    groups = [[dict(id=f'B00{i}', owner=i, box=box, mask_box=box, shape='vehicle', where='lot', frontage=True)]
              for i, box in enumerate(([90,105,113,130], [98,79,123,102]), 1)]
    c.dump(root/'groups.json', groups)
    for name in ('owners', 'bodies'):
        c.write(root/f'{name}.png', labels)
    for name in ('fixtures', 'protected', 'approved'):
        c.write_mask(root/f'{name}.png', ~lot)
    c.write_class_map(tmp_path/'work/map/class_stage1.png', np.ones(shape, np.uint8))
    args = SimpleNamespace(out=tmp_path, road_donor=None, max_generations=3, spot_generations=3)

    def generator(job, name, prompt):
        donor = c.read(job/'input.png')
        if 'B001' in str(job):
            donor[donor[:,:,2] == 210] = 130
        else:
            assert not (donor[:,:,2] == 210).any(), 'rear spot saw the earlier, uncleared frame'
            if name == 'attempt2':
                donor[(donor == 128).all(axis=2)] = [210,20,20]  # The retry brings the failed vehicle back.
        dest = job/name
        c.dump(dest/'request.json', {})
        c.write(dest/'raw.png', donor)
        c.dump(dest/'receipt.json', dict(accepted=True, output_sha256=c.sha(dest/'raw.png')))

    def alignment(ref, fixed, donor):
        return donor, np.ones(ref.shape[:2], bool), dict(p90=0)

    with patch.object(plan.clear, 'generate', side_effect=generator) as gen, patch.object(plan.concrete, 'align', side_effect=alignment):
        image, edited, held, _ = plan.repair(args, base, base, base, lot, lot, c.Units(shape[1]), SimpleNamespace(note=lambda *v: None))
    assert gen.call_count == 3
    assert edited[labels == 1].all() and not edited[labels == 2].any()
    assert held[labels == 2].all() and np.array_equal(image[labels == 2], base[labels == 2])
    assert not edited[labels == 0].any()  # no unrelated frontage overwritten
