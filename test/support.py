"""What the tests share: labels, a base test case and numerical derivatives.

Every test has one label, which decides how a failure is judged (see triage.py):

  @invariant('softmax')  A law that every correct version of the code obeys, whatever the
                         model looks like: derivatives match, no position sees the future, ...
  @design('gelu')        The code as it is now: this formula, this setting, this message.
                         It is meant to fail when that choice changes.

The arguments name the definitions under test. A bare name is in transformer.py; others are
written like 'generate.layout' or 'train.sh'. Without names, a test looks at all of the code.
Inside a test, subTest(covers=...) narrows the names, and subTest(kind='design') marks a part
of an invariant that only describes the present choice, such as the exact text of a message.

Import this module before numpy: it sets the number of BLAS threads and the import path.
"""

import collections
import contextlib
import itertools
import json
import os
import re
import signal
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')  # Threads only slow down tiny arrays.
os.environ.pop('TRAIN_PROGRESS', None)  # transformer.py reads it on import.

import numpy as np

import triage
from triage import OutOfTime, RecordedValueChanged

root = triage.root
sys.path.insert(0, str(root))
import transformer

dtypes = (np.float32, np.float64)
precision = {np.float32: 3e-5, np.float64: 1e-12}  # Relative rounding error to allow.


def invariant(*covers):
    return label('invariant', covers)


def design(*covers):
    return label('design', covers)


def label(kind, covers):
    def mark(test):
        test.kind, test.covers = kind, covers
        return test
    return mark


def known_bug(reason):
    """The code fails this test today. Once it is fixed, the suite asks to remove this line."""
    def mark(test):
        test.known_bug = reason
        return unittest.expectedFailure(test)
    return mark


def grid(**axes):
    """Every combination of the given values, as dictionaries."""
    return [dict(zip(axes, values)) for values in itertools.product(*axes.values())]


def freeze(item):
    """Make every array inside nested tuples, lists and dicts read-only, and return item."""
    if isinstance(item, np.ndarray):
        item.flags.writeable = False
    elif isinstance(item, dict):
        freeze(list(item.values()))
    elif isinstance(item, (tuple, list)):
        for part in item:
            freeze(part)
    return item


def slope(f, x, v):
    """d f(x + h v)/dh at h = 0 for a scalar f, and the relative accuracy to expect of it.

    The imaginary part of f(x + ih v) is h times the slope. Nothing is subtracted, so h can
    be tiny and the result is exact to rounding. This needs a smooth f, so it is compared
    with a central difference, which replaces it if they disagree (if, say, abs() enters
    the model).
    """
    h = 1e-5
    central = (f(x + h * v) - f(x - h * v)) / (2 * h)
    try:
        exact = np.imag(f(x + 1e-30j * v)) / 1e-30
    except TypeError:  # An operation without a complex version.
        return central, 1e-5
    if abs(exact - central) <= 1e-6 * abs(central) + 1e-8:
        return exact, 1e-10
    return central, 1e-5


class Interrupt(KeyboardInterrupt):
    """A simulated Ctrl-C, for Case.handles_interrupts()."""


class Case(unittest.TestCase):
    """Runs each test in an empty temporary folder with a time limit, and undoes what it sets."""

    time_limit = 60  # Seconds. A loop that never ends must fail, not hang the suite.
    baseline = triage.load_baseline()
    new_values = {}  # What recorded() saw in this run, for --accept.

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(folder.name)
        self.folder = Path(folder.name)
        self.rng = np.random.default_rng(1)

        def out_of_time(*_):
            raise OutOfTime(f'no result after {self.time_limit} s')
        self.addCleanup(signal.signal, signal.SIGALRM, signal.signal(signal.SIGALRM, out_of_time))
        signal.alarm(self.time_limit)
        self.addCleanup(signal.alarm, 0)

    def set(self, module, **values):
        """Replace attributes of a module until the end of the test."""
        for name, value in values.items():
            patch = mock.patch.object(module, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def environ(self, **values):
        """Set environment variables until the end of the test. None removes one."""
        patch = mock.patch.dict(os.environ, {k: v for k, v in values.items() if v is not None})
        patch.start()
        self.addCleanup(patch.stop)
        for name in values:
            if values[name] is None:
                os.environ.pop(name, None)

    def message(self, action, *args):
        """The error that action(*args) ends with, as text."""
        try:
            action(*args)
        except (Exception, SystemExit) as error:
            return f'{type(error).__name__}: {error}'
        self.fail('it did not raise an error')

    @contextlib.contextmanager
    def handles_interrupts(self):
        """Fail if the code lets a simulated Ctrl-C through, which would end the whole run."""
        try:
            yield
        except Interrupt:
            self.fail('a Ctrl-C was not caught')

    def normal(self, *shape, dtype=np.float64, scale=1.0):
        return (scale * self.rng.standard_normal(shape)).astype(dtype)

    def network(self, stack=('attention', 'mlp'), heads=2, C=5, T=4, d=8, h=6, dtype=np.float64):
        """Set the sublayers and number of heads, and return random weights for them.

        Only the names and shapes come from initialize_parameters. The gains and shifts are
        random too: at their initial 1 and 0 a missing factor would go unnoticed.
        """
        count = collections.Counter()
        layers = []
        for kind in stack:
            count[kind] += 1
            layers.append((kind, count[kind]))
        self.set(transformer, layers=tuple(layers), n_heads=heads)
        shapes = transformer.initialize_parameters(np.random.default_rng(0), C, T, d, h)
        return {name: self.normal(*w.shape, dtype=dtype, scale=0.5) + name.startswith('gamma')
                for name, w in shapes.items()}

    def tokens(self, *shape, C=5):
        return self.rng.integers(C, size=shape).astype(np.int32)

    def assertClose(self, got, expected, tol=1e-12, what='result'):
        """Same shape, and no element off by more than tol times the largest expected one."""
        got, expected = np.asarray(got), np.asarray(expected)
        self.assertEqual(got.shape, expected.shape, f'shape of {what}')
        if got.size == 0:
            return
        error = np.abs(got - expected)
        allowed = tol * (np.abs(expected).max() or 1)
        if not (error <= allowed).all():
            i = np.unravel_index(np.where(np.isnan(error), np.inf, error).argmax(), error.shape)
            place = f' at {[int(n) for n in i]}' if i else ''
            self.fail(f'{what} is off by {error[i]:.1e}{place}: got {got[i]}, expected '
                      f'{expected[i]} (allowed: {allowed:.1e})')

    def assertGradient(self, gradient, f, x, what='derivative', every=True):
        """gradient must be the derivative of the scalar f at x.

        Checks every element on its own, or with every=False all of them at once along one
        random direction, which is as sensitive and much cheaper but does not say where.
        """
        self.assertEqual(gradient.shape, x.shape, f'shape of the {what}')
        directions = np.eye(x.size).reshape(-1, *x.shape) if every else [self.normal(*x.shape)]
        largest = np.abs(gradient).max()
        for i, v in enumerate(directions):
            expected, tol = slope(f, x, v)
            got = (gradient * v).sum()
            allowed = tol * (largest * np.abs(v).sum() + abs(expected)) + 1e-14
            if not abs(got - expected) <= allowed:
                place = [int(n) for n in np.unravel_index(i, x.shape)] if every else 'a random direction'
                self.fail(f'{what} along {place} is {got:.10g}, but the slope of the function is '
                          f'{expected:.10g} (allowed difference: {allowed:.1e})')

    def recorded(self, tol=1e-9, **values):
        """Compare values with those in baseline.json. Numbers may differ by a relative tol."""
        values = json.loads(json.dumps(values))  # The types they will have when read back.
        self.new_values.setdefault(self.id(), {}).update(values)
        old = self.baseline['recorded'].get(self.id(), {})
        if missing := values.keys() - old.keys():
            raise RecordedValueChanged(f'nothing recorded yet for {", ".join(sorted(missing))}', new=True)
        if found := [line for name in values for line in differences(old[name], values[name], tol, name)]:
            more = f' (and {len(found) - 3} more)' if len(found) > 3 else ''
            raise RecordedValueChanged('; '.join(found[:3]) + more)


def differences(old, new, tol, name):
    """Describe where two values read from JSON differ."""
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted({*old, *new}):
            yield from differences(old.get(key), new.get(key), tol, f'{name}.{key}')
    elif isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        for i, pair in enumerate(zip(old, new)):
            yield from differences(*pair, tol, f'{name}[{i}]')
    elif isinstance(old, float) and isinstance(new, (int, float)):
        if not abs(old - new) <= tol * max(abs(old), abs(new)):
            yield f'{name} was {old}, now {new}'
    elif type(old) is not type(new) or old != new:
        yield f'{name} was {old!r}, now {new!r}'


def scratch_project(folder, **settings):
    """Copy the project's code to folder, replacing module settings such as n_iterations=20."""
    for path in triage.sources(root):
        text = path.read_text(encoding='utf-8')
        if path.name == 'transformer.py':
            for name, value in settings.items():
                text, found = re.subn(rf'(?m)^{name} = .*$', lambda _: f'{name} = {value!r}', text)
                if found != 1:
                    raise LookupError(f'transformer.py sets {name} {found} times, expected once')
        copy = folder / path.name
        copy.write_text(text, encoding='utf-8')
        copy.chmod(path.stat().st_mode)
    return folder
