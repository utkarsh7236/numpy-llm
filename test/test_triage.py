"""The suite's own tools: finding changes, judging failures and measuring derivatives."""

import re
import shutil
import subprocess
import sys
import textwrap
import types
from pathlib import Path

from support import Case, freeze, invariant, slope

import numpy as np

import triage
from triage import Failure, acceptable, not_acceptable, undecided


class Scan(Case):
    source = '''
        """A module."""
        import helper as h
        from other import tool
        size = 3  # Three.
        table = dict(one=lambda x: first(x))

        def first(x, n=size):
            """Say something."""
            y = x + 1  # Add one.
            return y * n

        def second(size):
            def inner(a):
                return a
            return first(size) + inner(h.half(size)) + tool('a  b')

        class Thing:
            limit = size

            @staticmethod
            def start(x):
                return second(x)

            def go(self):
                return self.start(1)

        if __name__ == '__main__':
            print(Thing().go())
        '''

    def scan(self, *replacements):
        source = textwrap.dedent(self.source)
        for old, new in replacements:
            self.assertEqual(source.count(old), 1, old)
            source = source.replace(old, new)
        return triage.scan_python('m', source)

    def changed(self, *replacements):
        return set(triage.changes(triage.fingerprints(self.scan()),
                                  triage.fingerprints(self.scan(*replacements))))

    @invariant('triage')
    def test_finds_what_uses_what(self):
        found = self.scan()
        self.assertEqual({name: d.kind for name, d in found.items()}, {
            'm.h': 'import', 'm.tool': 'import', 'm.size': 'setting', 'm.table': 'setting',
            'm.first': 'function', 'm.second': 'function', 'm.Thing': 'class', 'm.Thing.start': 'function',
            'm.Thing.go': 'function', 'm.__main__': 'main'})
        for name, used in [('m.first', {'m.size'}),  # Through the default value of n.
                           ('m.second', {'m.first', 'm.size', 'm.h', 'm.tool'}),
                           ('m.table', {'m.first', 'm.size'}), ('m.Thing.start', {
                               'm.second', 'm.first', 'm.size', 'm.h', 'm.tool'}),
                           ('m.Thing', found.keys() - {'m.table', 'm.__main__'}),
                           ('m.Thing.go', {'m.Thing.start', 'm.second', 'm.first', 'm.size', 'm.h', 'm.tool'}),
                           ('m.__main__', found.keys() - {'m.table'})]:
            with self.subTest(name=name):
                self.assertEqual(triage.used_by({name}, found) & found.keys(), used | {name})
        self.assertIn('helper.half', found['m.second'].uses)
        self.assertIn('other.tool', triage.used_by({'m.second'}, found))
        self.assertNotIn('m.size', found['m.second'].uses)  # That is its own argument.

    @invariant('triage')
    def test_only_real_changes_count(self):
        for edit in [('  # Three.', ''), ('"""Say something."""', '"""Say more."""'),
                     ('y = x + 1  # Add one.', 'y = x + 1'), ('def second(size):\n', 'def second(size):\n\n'),
                     ('"""A module."""', '"""Another one."""')]:
            with self.subTest(edit=edit):
                self.assertEqual(self.changed(edit), set())
        for edit, names in [(('x + 1', 'x + 2'), {'m.first'}), (('size = 3', 'size = 4'), {'m.size'}),
                            (('n=size', 'n=3'), {'m.first'}), (('@staticmethod', '@property'), {'m.Thing.start'}),
                            (('import helper as h', 'import helped as h'), {'m.h'}),
                            (("'a  b'", "'a b'"), {'m.second'}), (('def go(self):', 'def go(self, n=1):'), {'m.Thing.go'}),
                            (('limit = size', 'limit = 2'), {'m.Thing'}), (('go()', 'go'), {'m.__main__'}),
                            (('def first(', 'def third('), {'m.first', 'm.third'})]:
            with self.subTest(edit=edit):
                self.assertEqual(self.changed(edit), names)

    @invariant('triage')
    def test_scripts(self):
        """Comments do not count, but the #PBS lines are instructions."""
        script = Path('job.pbs')
        prints = []
        for text in ('#PBS -q a\n# Why\nrun  it\n', '#PBS -q a\nrun it\n', '#PBS -q b\nrun it\n'):
            script.write_text(text)
            prints.append(triage.fingerprints(triage.scan(self.folder))['job.pbs'])
        self.assertEqual(prints[0], prints[1])
        self.assertNotEqual(prints[1], prints[2])

    @invariant('triage')
    def test_names(self):
        known = ['transformer.generate', 'generate.main', 'a.main', 'a.only', 'train.sh']
        for name, full in [('generate', 'transformer.generate'), ('only', 'a.only'), ('a.main', 'a.main'),
                           ('train.sh', 'train.sh')]:
            self.assertEqual(triage.full_name(name, known), full)
        for name in ('main', 'nothing'):
            self.assertRaises(LookupError, triage.full_name, name, known)


class Judge(Case):
    """The table in triage.py. forward uses attention and mlp, which use softmax and gelu."""

    code = {name: triage.Definition('function', '', uses) for name, uses in {
        'forward': {'attention', 'mlp'}, 'attention': {'softmax'}, 'mlp': {'gelu'},
        'softmax': set(), 'gelu': set()}.items()}

    def judge(self, *failures, changed=(), intended=()):
        """Each failure is (kind, covered name) or (kind, covered name, origin)."""
        failures = [Failure('test', kind, {name}, *(origin or ['check']), 'message')
                    for kind, name, *origin in failures]
        triage.judge(failures, changed, intended, self.code)
        return [f.verdict for f in failures]

    @invariant('triage')
    def test_invariants_are_never_excused(self):
        for changed, intended in [((), ()), (['gelu'], ()), (['gelu'], ['gelu'])]:
            self.assertEqual(self.judge(('invariant', 'gelu'), changed=changed, intended=intended),
                             [not_acceptable])

    @invariant('triage')
    def test_design(self):
        for failing, changed, intended, verdict in [
                ('gelu', [], [], not_acceptable), ('gelu', ['gelu'], [], undecided),
                ('gelu', ['gelu'], ['gelu'], acceptable),
                ('forward', ['gelu'], ['gelu'], acceptable),  # It uses gelu.
                ('attention', ['gelu'], ['gelu'], not_acceptable),  # It does not.
                ('gelu', ['softmax'], ['gelu'], not_acceptable),  # Declared but not changed.
                ('gelu', ['environment.numpy'], [], undecided),
                ('gelu', ['environment.numpy'], ['environment.numpy'], acceptable)]:
            with self.subTest(failing=failing, changed=changed, intended=intended):
                self.assertEqual(self.judge(('design', failing), changed=changed, intended=intended), [verdict])

    @invariant('triage')
    def test_a_declared_change_does_not_hide_another_one(self):
        both = dict(changed=['gelu', 'softmax'], intended=['gelu'])
        # softmax was only rearranged: its own tests pass.
        self.assertEqual(self.judge(('design', 'gelu'), ('design', 'forward'), **both), [acceptable] * 2)
        # softmax fails too, so forward may fail because of either.
        self.assertEqual(self.judge(('design', 'gelu'), ('design', 'softmax'), ('design', 'forward'), **both),
                         [acceptable, undecided, undecided])

    @invariant('triage')
    def test_crashes_and_endless_loops_are_never_excused(self):
        for kind in ('invariant', 'design'):
            for origin in ('crash', 'time'):
                self.assertEqual(self.judge((kind, 'gelu', origin), changed=['gelu'], intended=['gelu']),
                                 [not_acceptable])

    @invariant('triage')
    def test_a_test_that_no_longer_fits_the_code(self):
        """The law went unchecked, so it stays open, unless the function is gone on purpose."""
        call = ('invariant', 'gelu', 'call')
        self.assertEqual(self.judge(call), [not_acceptable])
        self.assertEqual(self.judge(call, changed=['gelu']), [undecided])
        self.assertEqual(self.judge(call, changed=['gelu'], intended=['gelu']), [undecided])
        gone = ('invariant', 'tanh', 'call')
        self.assertEqual(self.judge(gone, changed=['tanh']), [undecided])
        self.assertEqual(self.judge(gone, changed=['tanh'], intended=['tanh']), [acceptable])

    @invariant('triage')
    def test_tests_without_names_look_at_everything(self):
        def judge(changed, origin):
            failure = Failure('test', 'invariant', set(), origin, 'message')
            triage.judge([failure], changed, (), self.code)
            return failure.verdict
        self.assertEqual(judge(['gelu'], 'check'), not_acceptable)
        self.assertEqual(judge(['gelu'], 'call'), undecided)
        self.assertEqual(judge([], 'call'), not_acceptable)

    @invariant('triage')
    def test_code_without_a_test_stays_undecided(self):
        for intended in ([], ['gelu']):
            self.assertEqual(self.judge(('invariant', 'gelu', 'none'), changed=['gelu'], intended=intended),
                             [undecided])

    code_that_fails = textwrap.dedent('''
        def refuse(x):
            if x:
                raise ValueError(
                    f'no {x}')

        def refuse_badly(x):
            raise ValueError(f'{nothing}')

        def leave(x):
            raise SystemExit('bye')

        def crash(x):
            return 1 / 0

        def call(f):
            return f(1)

        def call_and_crash(f):
            return f() / 0
        ''')

    @invariant('triage')
    def test_origin(self):
        """How each failure came about, for code that claims to be from transformer.py. The file
        itself may have changed in the meantime, so its lines must not matter."""
        project = {}
        exec(compile(self.code_that_fails, triage.root / 'transformer.py', 'exec'), project)
        project = types.SimpleNamespace(**project)

        def origin(action):
            try:
                action()
            except (Exception, SystemExit) as error:
                return triage.origin(error, error.__traceback__, self)

        def two(a, b):
            """Stands in for a function that takes one argument now."""

        def broken(*_):
            raise StopIteration  # Such as a list of prepared answers that has run out.

        def hang():
            raise triage.OutOfTime

        def unchecked():
            raise triage.Unchecked
        for action, expected in [
                (self.fail, 'check'), (lambda: project.refuse(1), 'check'), (lambda: project.leave(1), 'check'),
                (lambda: project.crash(1), 'crash'), (lambda: project.refuse_badly(1), 'crash'),
                (lambda: project.call_and_crash(lambda: 1), 'crash'),
                (lambda: project.crash(), 'call'), (lambda: project.gone, 'call'), (lambda: [][0], 'call'),
                (lambda: project.call(two), 'call'), (lambda: project.call(broken), 'call'),
                (hang, 'time'), (unchecked, 'none')]:
            with self.subTest(action=action):
                self.assertEqual(origin(action), expected)

    @invariant('triage')
    def test_where_to_look(self):
        failures = [Failure('test', 'invariant', {name}, 'check', '', verdict=not_acceptable)
                    for name in ('forward', 'mlp', 'gelu')]
        self.assertEqual(triage.look_first(failures, {}, self.code), ['gelu'])
        self.assertEqual(triage.look_first(failures, {'mlp': None, 'softmax': None}, self.code), ['mlp'])


class Measuring(Case):
    """Checks that let mistakes through would be worse than none."""

    @invariant('triage')
    def test_slope(self):
        x, v = self.normal(4), self.normal(4)
        for f, expected in [(lambda x: np.exp(x).sum(), (np.exp(x) * v).sum()),
                            (lambda x: np.abs(x).sum(), (np.sign(x) * v).sum()),  # No complex slope.
                            (lambda x: np.maximum(x, 0).sum(), ((x > 0) * v).sum()),
                            (lambda x: 7.0, 0)]:
            value, tol = slope(f, x, v)
            self.assertLess(abs(value - expected), 10 * tol * max(1, abs(expected)))

    @invariant('triage')
    def test_small_errors_are_noticed(self):
        x = self.normal(2, 3)
        right = np.cos(x)
        for every in (True, False):
            self.assertGradient(right, lambda x: np.sin(x).sum(), x, every=every)
            for wrong in (right * (1 + 1e-8), right + 1e-8, right.T, np.zeros_like(right), right * np.nan):
                with self.assertRaises(AssertionError):
                    self.assertGradient(wrong, lambda x: np.sin(x).sum(), x, every=every)
        self.assertClose(right, right + 1e-13)
        for wrong in (right + 1e-11, right.T, right[None], right * np.nan):
            with self.assertRaises(AssertionError):
                self.assertClose(wrong, right)

    @invariant('triage')
    def test_freeze(self):
        array = np.zeros(2)
        freeze({'a': [(array, 1)]})
        with self.assertRaises(ValueError):
            array += 1


class Workflow(Case):
    """python test on a project with one setting and two functions."""

    code = 'scale = 2\n\n\ndef double(x):\n    return scale * x\n\n\ndef slope_of_double(x):\n    return scale\n'
    tests = textwrap.dedent('''
        from support import Case, design, invariant
        import transformer as t

        class Double(Case):
            @invariant('double', 'slope_of_double')
            def test_slope(self):
                self.assertEqual(t.double(4) - t.double(3), t.slope_of_double(3))

            @design('double')
            def test_formula(self):
                self.assertEqual(t.double(3), 6)

            @design('double')
            def test_value(self):
                self.recorded(value=t.double(5.0))

            @invariant('double')
            def test_zero(self):
                with self.subTest(kind='design'):
                    self.assertEqual(t.double(1), 2)
                self.assertEqual(t.double(0), 0)
        ''')

    def run_tests(self, *arguments):
        run = subprocess.run([sys.executable, '-B', 'project/test', *arguments], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        verdict = re.search(r'Verdict: ([A-Z ]+)\.', run.stdout)
        return run.returncode, verdict and verdict[1], run.stdout

    @invariant('triage')
    def test_from_change_to_new_baseline(self):
        project = Path('project')
        (project / 'test').mkdir(parents=True)
        for name in ('__main__.py', 'support.py', 'triage.py'):
            shutil.copy(triage.folder / name, project / 'test' / name)
        code, tests = project / 'transformer.py', project / 'test/test_double.py'
        code.write_text(self.code)
        tests.write_text(self.tests)

        def expect(status, verdict, *arguments, says=''):
            result = self.run_tests(*arguments)
            self.assertEqual(result[:2], (status, verdict), result[2])
            self.assertIn(says, result[2])
        expect(0, acceptable, '--accept', says='Recorded')
        expect(0, None, says='4 tests with 1 cases')
        expect(1, None, '--accept', 'double', says='needs a run of all the tests')
        expect(1, None, '--intended', 'triple', says='not a function')

        # A rearrangement changes the code but fails no test.
        code.write_text(self.code.replace('scale * x', 'x * scale'))
        expect(0, None, says='record it with --accept')

        # A new value for a setting: first undecided, then acceptable once it is declared.
        code.write_text(self.code.replace('scale = 2', 'scale = 3'))
        expect(1, undecided, says='scale: 2 -> 3')
        expect(1, undecided, '--changed', says='--intended scale')
        expect(1, undecided, '--accept', says='Nothing was recorded')
        expect(1, undecided, '-x', says='1 failed')
        expect(0, acceptable, '--intended', 'scale', '-x', says='3 failed')
        expect(1, acceptable, '--intended', 'scale', '--accept', says='by hand')
        new_tests = self.tests.replace('6)', '9)').replace('(1), 2)', '(1), 3)')
        tests.write_text(new_tests)
        expect(0, acceptable, '--intended', 'scale', '--accept', says='Recorded')
        expect(0, None, says='4 tests')

        # Someone edits the code during the run, so that some tests see the old version.
        tests.write_text(new_tests + textwrap.dedent('''
            from pathlib import Path
            with open(Path(t.__file__), 'a') as file:
                file.write('more = 1\\n')
            '''))
        expect(1, undecided, '--accept', says='edited during this run')
        tests.write_text(new_tests)
        code.write_text(self.code.replace('scale = 2', 'scale = 3'))
        expect(0, None, says='4 tests')

        # Mistakes: one that breaks a law, one that crashes, and one that cannot be loaded.
        changed = self.code.replace('scale = 2', 'scale = 3')
        code.write_text(changed.replace('scale * x', 'scale * x * x'))
        expect(1, not_acceptable, '--intended', 'double', says='Look first at: double')
        code.write_text(changed.replace('scale * x', 'scale * y'))
        expect(1, not_acceptable, '--intended', 'double', says='the code crashed')
        code.write_text(changed.replace('return', 'retrun'))
        expect(1, not_acceptable, says='cannot be loaded')

        # A law that can no longer be checked the old way stays undecided.
        code.write_text(changed.replace('def slope_of_double(x)', 'def slope_of_double()'))
        expect(1, undecided, '--intended', 'slope_of_double', says='adapt its call')
