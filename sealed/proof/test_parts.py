"""Launcher parts that need no container and no model: python3 -m unittest sealed.proof.test_parts"""
import json
import os
from pathlib import Path
import tempfile
import unittest

from sealed import __main__ as main, desk, session
from sealed.box import Folder


class Parts(unittest.TestCase):
    def setUp(self):
        self.t = Path(tempfile.mkdtemp())
        self.away = Path(tempfile.mkdtemp())
        (self.away / 'secret.txt').write_text('no')
        (self.t / 'a').mkdir()
        (self.t / 'a/x.txt').write_text('hi')
        os.symlink(self.away / 'secret.txt', self.t / 'a/link')
        os.symlink(self.away, self.t / 'away')
        os.mkfifo(self.t / 'pipe')
        self.f = Folder(self.t)

    def test_links_are_never_followed(self):
        self.assertEqual(self.f.read('a/x.txt'), b'hi')
        for bad in ('a/link', 'away/secret.txt', '../x', 'a/../../x', str(self.away / 'secret.txt'), 'pipe'):
            with self.assertRaises((OSError, ValueError), msg=bad):
                self.f.read(bad)
        with self.assertRaises((OSError, ValueError)):
            self.f.write('away/new', b'x')
        self.assertFalse(self.f.has('a/link'))

    def test_write_replaces_a_planted_link(self):
        os.symlink(self.away / 'planted', self.t / 'usage.json')
        self.f.json('usage.json', dict(a=1))
        self.assertFalse((self.away / 'planted').exists())
        self.assertEqual(json.loads((self.t / 'usage.json').read_text()), dict(a=1))

    def test_prompts_are_word_for_word(self):
        text = (main.PROMPTS / 'reviewer-prompt.md').read_text()
        for which in ('inspector', 'grader'):
            self.assertIn(main.reviewer_prompt(which).strip(), text)
        self.assertNotIn('Prompt 2', main.reviewer_prompt('inspector'))
        self.assertNotIn('Prompt 1', main.reviewer_prompt('grader'))
        self.assertIn('Never invent', main.rules_text())
        self.assertEqual(main.editor_prompt(.4)[1], '24 minutes')

    def test_cost_matches_claude_code(self):
        m = session.Meter()
        m.stream(dict(type='message_start', message=dict(id='1', model='claude-opus-5-6', usage=dict(
            input_tokens=2, cache_creation_input_tokens=717, cache_creation=dict(ephemeral_1h_input_tokens=717), output_tokens=1))))
        m.stream(dict(type='message_delta', usage=dict(output_tokens=206)))
        self.assertAlmostEqual(m.cost, 0.009864, 6)             # what Claude Code itself reported for this call

    def test_cost_counts_words_while_they_are_written(self):
        m = session.Meter()
        m.stream(dict(type='message_start', message=dict(id='1', model='claude-opus-5-6', usage=dict(output_tokens=1))))
        for _ in range(100):
            m.stream(dict(type='content_block_delta', delta=dict(type='text_delta', text='x' * 300)))
        self.assertGreater(m.cost, .15)
        m.stream(dict(type='message_delta', usage=dict(output_tokens=8000)))
        self.assertAlmostEqual(m.cost, .16, 6)

    def test_only_the_picture_asked_for_passes(self):
        asked = dict(referenced_image_paths=['/mnt/desk/image-1.jpg'], prompt='make it "day");\n then stop')
        good = '// @exec: {"yield_time_ms": 120000}\nconst r = await tools.image_gen__imagegen(' + json.dumps(asked) + '); generatedImage(r);'
        self.assertTrue(desk.allowed(['exec: ' + good], asked))
        other = json.dumps(dict(asked, referenced_image_paths=['/mnt/desk/../e/x.png']))
        for bad in (['exec: await tools.exec_command({cmd:"ls"})'], ['exec: ' + good + ' tools.exec_command({})'], ['exec: text("hi")'], ['shell: ls'], [], ['exec: ' + good] * 2,
                    ['exec: const r = await tools.image_gen__imagegen(' + other + '); generatedImage(r);'], ['exec: const t = tools; ' + good]):
            self.assertFalse(desk.allowed(bad, asked), bad)

    def test_find_json(self):
        self.assertEqual(main.find_json('x [1,2] y [{"a":[1]},{"b":2}] z', '['), [{'a': [1]}, {'b': 2}])


class Stops(unittest.TestCase):
    """The messages Claude Code sends, fed to a session without starting one."""

    def session(self):
        s = session.Session.__new__(session.Session)
        s.model, s.role, s.meter, s.init, s.result, s.plan = 'claude-opus-5-6', 'editor', session.Meter(), None, None, None
        s.expected = sorted(f'mcp__photo__{t}' for t in session.TOOLS['editor'])
        s.log = open(os.devnull, 'w')
        self.addCleanup(s.log.close)
        return s

    def kind(self, **message):
        try:
            self.session()._take(json.dumps(message))
        except session.Stop as e:
            return e.kind

    def test_start_up_check(self):
        tools = [f'mcp__photo__{t}' for t in session.TOOLS['editor']]
        good = dict(type='system', subtype='init', apiKeySource='none', model='claude-opus-5-6', tools=tools)
        self.assertIsNone(self.kind(**good))
        self.assertEqual(self.kind(**dict(good, tools=tools + ['Bash'])), 'tools')
        self.assertEqual(self.kind(**dict(good, tools=tools[1:])), 'tools')
        self.assertEqual(self.kind(**dict(good, tools=[])), 'tools')
        self.assertEqual(self.kind(**dict(good, model='claude-haiku-5-5')), 'tools')
        self.assertEqual(self.kind(**dict(good, apiKeySource='ANTHROPIC_API_KEY')), 'billing')

    def test_overage_and_plan_limit(self):
        info = dict(status='allowed', isUsingOverage=False, unifiedWindows={'seven_day': {'utilization': .13}})
        self.assertIsNone(self.kind(type='rate_limit_event', rate_limit_info=info))
        self.assertEqual(self.kind(type='rate_limit_event', rate_limit_info=dict(info, isUsingOverage=True)), 'billing')
        self.assertEqual(self.kind(type='rate_limit_event', rate_limit_info=dict(info, status='rejected')), 'plan')

    def test_a_reviewers_billing_stop_ends_the_whole_job(self):
        h = AfterAKill()
        h.setUp()
        job = main.Job(h.h)
        job.trouble(session.Stop('billing', 'paid overage is in use'))
        with self.assertRaises(session.Stop):
            job.check_limits()


class AfterAKill(unittest.TestCase):
    """What the next launcher makes of a job whose launcher was killed."""

    def setUp(self):
        self.h = Path(tempfile.mkdtemp()) / 'test-job'
        (self.h / 'job/requests/picture/a-1').mkdir(parents=True)
        (self.h / 'private').mkdir()
        (self.h / 'private/original.jpg').write_bytes(b'x')
        (self.h / 'job/requests/picture/a-1/request.json').write_text('{"images":["image-1.png"],"prompt":"day"}')
        self.state = dict(name='test-job', status='running', account='nick', model='m', effort='low', limits=dict(hours=1, dollars=5, pictures=1, looks=2),
                          used=dict(seconds=0.0, dollars=1.0, pictures=1, looks=0, inspections=0, overhead=0), refused={}, sessions=[], calls=[],
                          progress=dict(at=0, seconds=300.0, live=2.0, tokens={}, session_seconds=290), pending={'requests/picture/a-1': 'picture'})
        (self.h / 'private/state.json').write_text(json.dumps(self.state))

    def test_time_and_money_are_counted_once(self):
        job = main.Job(self.h)
        job.own()
        self.assertEqual(job.state['used']['seconds'], 300)
        self.assertAlmostEqual(job.state['used']['dollars'], 1 + 2 + main.UNKNOWN['picture'])
        self.assertTrue(job.state['sessions'][0]['killed'])
        again = main.Job(self.h)
        job.held.close()
        again.own()
        self.assertAlmostEqual(again.dollars(), 3.45)

    def test_a_call_in_flight_is_not_made_again(self):
        job = main.Job(self.h)
        made = []
        d = desk.Desk(job.files, job.private, job.count, job.spent, lambda *a: made.append(a), lambda t: None)
        d.start()
        d.close()
        self.assertIn('interrupted', json.loads((self.h / 'job/requests/picture/a-1/receipt.json').read_text())['error'])
        self.assertEqual(job.state['used']['pictures'], 1)
        self.assertFalse(made or list((self.h / 'private/calls').iterdir()))

    def test_a_second_launcher_is_refused_and_changes_nothing(self):
        first = main.Job(self.h)
        first.own()
        before = (self.h / 'private/state.json').read_text()
        with self.assertRaises(SystemExit):
            main.Job(self.h).own()
        self.assertEqual((self.h / 'private/state.json').read_text(), before)

    def test_limits(self):
        job = main.Job(self.h)
        with self.assertRaises(desk.Limit):
            job.count('picture')
        self.assertEqual([job.count('look'), job.count('look')], [1, 0])
        with self.assertRaises(desk.Limit):
            job.count('look')
        self.assertEqual([job.count('inspect'), job.count('inspect')], [1, 0])
        with self.assertRaises(desk.Limit):
            job.count('inspect')
        job.state['used']['dollars'] = 5
        with self.assertRaises(session.Stop):
            job.check_limits()

    def test_anything_in_the_editors_accepted_file(self):
        job = main.Job(self.h)
        for text in ('', 'x' * 2_000_000, '../../private/state.json', '\0\0'):
            (self.h / 'job/accepted.txt').write_text(text)
            self.assertIsNone(main.best_version(job))


if __name__ == '__main__':
    unittest.main()
