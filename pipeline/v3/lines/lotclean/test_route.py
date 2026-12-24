"""--clean-lot in the one command. Run: python -m pytest pipeline/v3/lines/lotclean/test_route.py"""
from pipeline.v3.front.common import dump, load
from pipeline.v3.lines.onetoone.test_route import after, call, case  # noqa: F401  (the fixture and the stand-in for the child commands)


def names(case):
    dump(case/'names.json', [])
    return case/'names.json'


def test_off_is_the_old_command(case):
    code, commands, _ = call(case, '--aerial', case/'aerial.json', '--line-keep')
    assert code == 0 and [c[2].rsplit('.', 1)[1] for c in commands] == ['magnet', 'natural', 'natural']
    assert after(commands[-1], '--slab').endswith('05-condition/master.png') and not (case/'out/lotclean').exists()


def test_the_cleaner_runs_after_placement_and_the_painter_uses_it(case):
    code, commands, err = call(case, '--aerial', case/'aerial.json', '--line-keep', '--clean-lot', names(case))
    assert code == 0, err
    assert [c[2].rsplit('.', 1)[1] for c in commands] == ['magnet', 'natural', 'natural', 'lotclean', 'natural']
    layer, clean, paint = commands[2:]
    room = (case/'out').resolve()/'lotclean'
    assert after(layer, '--out') == str(room/'layer') and after(clean, '--paint') == str(room/'layer/render_paint_layer.png')
    assert after(clean, '--wires').endswith('handoff/wires.png') and after(clean, '--names') == str(case/'names.json')
    assert after(clean, '--front') == load(case/'handoff/handoff.json')['front_run']
    assert after(paint, '--slab') == str(room/'clean.png') and after(paint, '--out') == str((case/'out').resolve())


def test_a_failed_cleaner_leaves_no_picture(case):
    (case/'out').mkdir()
    (case/'out/render.png').write_text('an earlier picture')
    code, commands, _ = call(case, '--aerial', case/'aerial.json', '--clean-lot', names(case), fail=4)
    assert code == 3 and len(commands) == 4 and commands[-1][2].endswith('lotclean')
    assert (case/'out/render.png').read_text() != 'an earlier picture'      # the stand-in painter always writes here


def test_it_makes_the_clean_photo_so_it_takes_none(case):
    code, commands, err = call(case, '--aerial', case/'aerial.json', '--clean-lot', names(case), '--slab', case/'run/05-condition/master.png')
    assert code == 2 and not commands and '--slab' in err
