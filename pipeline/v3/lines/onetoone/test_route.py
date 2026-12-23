"""The one command's two routes. Run: python -m pytest pipeline/v3/lines/onetoone/test_route.py"""
import contextlib
import io
import json
import subprocess
from unittest.mock import patch

import numpy as np
import pytest

from pipeline.v3.front.common import dump, load, write
from pipeline.v3.front.handoff import build
from pipeline.v3.lines.from_front import main


@pytest.fixture
def case(tmp_path):
    shape = 24, 40
    write(tmp_path/'run/00-photo/source.png', np.zeros((*shape, 3), np.uint8))
    write(tmp_path/'run/05-condition/master.png', np.zeros((*shape, 3), np.uint8))
    write(tmp_path/'run/03-masks/lot.png', np.full(shape, 255, np.uint8))
    build(tmp_path/'run', tmp_path/'handoff')
    for k in ('camera', 'drone', 'saved'):
        dump(tmp_path/f'{k}.json', {})
    mark = lambda i, c: dict(id=i, color=c, row='R', type='stall_line', group='g', ground_ft=[[0, 0], [0, 18]])
    dump(tmp_path/'aerial.json', dict(marks=[mark('old', 'blue'), mark('both', 'blue')]))
    dump(tmp_path/'trace.json', dict(marks=[mark('new', 'yellow'), mark('both', 'yellow')]))
    return tmp_path


def call(case, *extra, status=('placed', 'unproven'), fail=None):
    """(exit code, commands, stderr). Placement is replaced by its receipts; ``fail``: the command number that breaks."""
    commands = []

    def child(command, check):
        commands.append(command)
        if fail == len(commands):
            raise subprocess.CalledProcessError(3, command)
        if '--aerial-first' in command:
            out = case/'out/placement'
            dump(out/'ledger.json', dict(groups=[dict(status=s) for s in status]))
            dump(out/'magnet_log.json', dict(summary={}))
            dump(out/'result.json', {})
        elif 'render' in command:
            (case/'out/render.png').write_text('painted')
        elif command[2].endswith('magnet') and '--out' in command:
            dump(case/'out/placement/prior/result.json', {})
    err = io.StringIO()
    args = ['--handoff', case/'handoff', '--camera', case/'camera.json', '--drone', case/'drone.json', '--out', case/'out', *extra]
    with patch('pipeline.v3.lines.from_front.subprocess.run', child), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
        try:
            code = main([str(a) for a in args])
        except SystemExit as stop:
            code = stop.code
    return code, commands, err.getvalue()


def after(command, flag):
    return command[command.index(flag)+1] if flag in command else None


def test_both_switches_off_is_the_old_command(case):
    code, commands, _ = call(case, '--aerial', case/'aerial.json', '--line-keep')
    assert code == 0 and [c[2].rsplit('.', 1)[1] for c in commands] == ['magnet', 'natural', 'natural']
    assert not any(f in c for c in commands for f in ('--aerial-first', '--prior', '--follow-drone')) and not (case/'out/route.json').exists()


def test_the_route_makes_its_own_prior(case):
    code, (prior, place, marks, paint), _ = call(case, '--aerial', case/'aerial.json', '--aerial-first', case/'trace.json', '--line-keep')
    made = str((case/'out/placement/prior/result.json').resolve())
    assert code == 0 and '--aerial-first' not in prior and '--line-keep' not in prior and after(prior, '--aerial') == str(case/'aerial.json')
    assert after(place, '--prior') == made and after(place, '--aerial-first') == str(case/'trace.json') and '--line-keep' in place
    assert '--follow-drone' not in place
    doc = load(case/'out/route.json')
    assert doc['route'] == 'aerial-first' and doc['prior']['source'].startswith('made by this command') and doc['prior']['path'] == made
    assert {'original', 'clean', 'lot', 'camera', 'drone', 'aerial', 'aerial_first'} | {'placement_lot'} <= set(doc['inputs']) and doc['groups'] == dict(placed=1, unproven=1)
    assert all(len(v['sha256']) == 64 for v in doc['inputs'].values())


def test_the_line_keep_switches_reach_the_placement_step_only(case):
    route = ['--aerial', case/'aerial.json', '--aerial-first', case/'trace.json', '--line-keep']
    code, commands, _ = call(case, *route)
    assert code == 0 and not any(str(x).startswith('--keep-drone') for c in commands for x in c) and 'line_keep_also_gets' not in load(case/'out/route.json')
    for more in (['--keep-drone-trace'], ['--keep-drone-symbols'], ['--keep-drone-trace', '--keep-drone-symbols']):
        code, commands, _ = call(case, *route, *more)
        assert code == 0 and [[x for x in c if str(x).startswith('--keep-drone')] for c in commands] == [[], more, [], []]
        assert load(case/'out/route.json')['line_keep_also_gets'] == more
    for bad in (['--keep-drone-trace', '--line-keep', '--aerial', case/'aerial.json'], ['--keep-drone-symbols', *route[:-1]]):
        code, commands, err = call(case, *bad)
        assert code == 2 and commands == [] and 'only with --aerial-first and --line-keep' in err


def test_a_saved_prior_replays_without_the_aerial(case):
    code, commands, _ = call(case, '--aerial-first', case/'trace.json', '--prior', case/'saved.json', '--follow-drone')
    assert code == 0 and len(commands) == 3 and '--follow-drone' in commands[0] and after(commands[0], '--prior') == str(case/'saved.json')
    assert load(case/'out/route.json')['prior']['source'] == 'given with --prior'


@pytest.mark.parametrize('extra, words', [
    (['--aerial-first', 'trace.json', '--prior', 'gone.json'], '--prior: '), (['--aerial-first', 'trace.json'], '--aerial'),
    (['--aerial', 'aerial.json', '--follow-drone'], 'belong to the --aerial-first route'), (['--aerial', 'aerial.json', '--prior', 'saved.json'], 'belong to'),
    (['--aerial-first', 'trace.json', '--result', 'saved.json'], 'already placed')])
def test_bad_or_missing_inputs_stop_before_anything_runs(case, extra, words):
    code, commands, err = call(case, *[case/x if x.endswith('.json') else x for x in extra])
    assert code == 2 and commands == [] and words in err


def test_a_prior_cut_for_another_handoff_is_refused(case):
    dump(case/'saved.json', dict(line_keep={}, marks=[]))
    assert call(case, '--aerial-first', case/'trace.json', '--prior', case/'saved.json')[0] == 0        # an empty receipt is no receipt
    (case/'saved.json').write_text(json.dumps(dict(line_keep=dict(ground=1))))
    code, commands, err = call(case, '--aerial-first', case/'trace.json', '--prior', case/'saved.json')
    assert code == 2 and commands == [] and 'line-keep ground receipt' in err


@pytest.mark.parametrize('fail, step', [(1, 'making the prior'), (2, 'placing the aerial trace'), (3, 'marks and paint')])
def test_a_failed_step_is_named_and_nothing_falls_back(case, fail, step):
    code, commands, err = call(case, '--aerial', case/'aerial.json', '--aerial-first', case/'trace.json', fail=fail)
    assert code == 3 and len(commands) == fail and step in err and 'was not used in its place' in err


def test_a_placement_with_no_proven_group_is_a_failure_not_the_prior(case):
    code, commands, err = call(case, '--aerial', case/'aerial.json', '--aerial-first', case/'trace.json', status=('unproven',))
    assert code == 1 and len(commands) == 2 and 'proved none of the 1 groups' in err


def test_lines_kept_from_the_prior_keep_their_traced_colour(case):
    _, (_, _, marks, _), _ = call(case, '--aerial', case/'aerial.json', '--aerial-first', case/'trace.json')
    assert {m['id']: m['color'] for m in load(after(marks, '--aerial'))['marks']} == dict(new='yellow', both='yellow', old='blue')
    _, (_, _, marks, _), _ = call(case, '--aerial', case/'trace.json', '--aerial-first', case/'trace.json')
    assert after(marks, '--aerial') == str(case/'trace.json')                   # one trace for both: nothing to add


def test_an_earlier_run_in_the_same_folder_cannot_pass_for_this_one(case):
    route = ['--aerial', case/'aerial.json', '--aerial-first', case/'trace.json']
    assert call(case, *route)[0] == 0 and (case/'out/route.json').exists() and (case/'out/render.png').exists()
    for fail in (1, 2, 3, 4):
        call(case, *route)
        assert call(case, *route, fail=fail)[0] == 3 and not (case/'out/route.json').exists() and not (case/'out/render.png').exists()
    call(case, *route)
    assert call(case, '--aerial', case/'aerial.json')[0] == 0 and not (case/'out/route.json').exists()


def test_a_prior_inside_the_output_folder_is_not_overwritten(case):
    dump(case/'out/placement/result.json', dict(marks=['mine']))
    code, commands, err = call(case, '--aerial-first', case/'trace.json', '--prior', case/'out/placement/result.json')
    assert code == 2 and commands == [] and 'would overwrite it' in err and load(case/'out/placement/result.json') == dict(marks=['mine'])


def test_the_receipt_names_every_layer_that_shapes_the_paint(case):
    write(case/'more.png', np.zeros((24, 40), np.uint8))
    assert call(case, '--aerial', case/'aerial.json', '--aerial-first', case/'trace.json', '--extra-pavement', case/'more.png')[0] == 0
    assert load(case/'out/route.json')['inputs']['extra_pavement']['path'] == str(case/'more.png')
