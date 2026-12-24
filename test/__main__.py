"""Run the tests and judge the failures.

Usage: .venv/bin/python test [word ...] [options]

  word ...            only tests with a word in their name, or that cover a function,
                      setting or script of that name
  --changed           only tests of code that changed since the baseline, and of what uses it
  --intended NAME ... functions, settings or scripts whose behaviour was meant to change
  --accept            make the present code and values the new baseline. Refused unless every
                      test passes or fails acceptably
  -x                  stop at the first failure that is not acceptable
  -v                  show where every failing case went wrong

The exit status is 0 if every test passes or its failure is acceptable. README.md in this
folder says what to do about each verdict, and triage.py how it is reached.
"""

import argparse
import itertools
import sys
import time
import traceback
import unittest
from pathlib import Path

import triage
from triage import acceptable, not_acceptable, undecided

advice = {
    not_acceptable: 'something is wrong',
    undecided: 'mistakes, or meant to be?',
    acceptable: 'bring these tests up to date'}


class Result(unittest.TestResult):
    """Collects a triage.Failure for every failing case."""

    def __init__(self, known, stops=lambda failure: False):
        super().__init__()
        self.known = known  # The names of all definitions, now and in the baseline.
        self.stops = stops  # Says whether to stop after a failure.
        self.failed, self.cases, self.bugs, self.fixed = [], {}, [], []

    def note(self, test, error, params=None):
        error_type, error, trace = error
        method = getattr(test, getattr(test, '_testMethodName', ''), None)
        params = dict(params or {})
        kind = params.pop('kind', getattr(method, 'kind', 'invariant'))
        covers = params.pop('covers', getattr(method, 'covers', ()))
        covers = (covers,) if isinstance(covers, str) else covers
        frames = [f'{Path(frame.filename).name}:{frame.lineno}' for frame in traceback.extract_tb(trace)
                  if Path(frame.filename).is_relative_to(triage.root) and '.venv' not in frame.filename]
        message = str(error) if isinstance(error, AssertionError) else f'{error_type.__name__}: {error}'
        self.failed.append(triage.Failure(
            test=test.id(), kind=kind,
            covers={self.full_name(name) for name in covers}, origin=triage.origin(error, trace, test),
            message=message.strip(), trace=' > '.join(frames),
            case=', '.join(f'{name}={getattr(value, "__name__", value)}' for name, value in params.items()),
            recorded=isinstance(error, triage.RecordedValueChanged), new=getattr(error, 'new', False)))
        if self.stops(self.failed[-1]):
            self.stop()

    def full_name(self, name):
        try:
            return triage.full_name(name, self.known)
        except LookupError:
            return name

    def addFailure(self, test, error):
        super().addFailure(test, error)
        self.note(test, error)

    def addError(self, test, error):
        super().addError(test, error)
        self.note(test, error)

    def addSubTest(self, test, subtest, error):
        super().addSubTest(test, subtest, error)
        self.cases[test.id()] = self.cases.get(test.id(), 0) + 1
        if error is not None:
            message = {'case': subtest._message} if isinstance(subtest._message, str) else {}
            self.note(test, error, {**message, **subtest.params})

    def addExpectedFailure(self, test, error):
        super().addExpectedFailure(test, error)
        self.bugs.append(f'{test.id()}: {getattr(test, test._testMethodName).known_bug}')

    def addUnexpectedSuccess(self, test):
        super().addUnexpectedSuccess(test)
        self.fixed.append(test.id())


def select(tests, words, changed, definitions, full_name):
    """Return (heading, test) for the tests that match the words and, unless changed is None,
    cover something in it: first those of the changed code, then those of what uses it.

    Tests without names in their label look at all of the code, so they always count.
    """
    chosen = []
    for test in tests:
        method = getattr(test, getattr(test, '_testMethodName', ''), None)
        covers = {full_name(name) for name in getattr(method, 'covers', ())}
        if words and not any(word in test.id() or full_name(word) in covers for word in words):
            continue
        if changed is None:
            chosen.append((test.id().split('.')[0], 0, test))
        elif not covers or covers & changed.keys():
            chosen.append(('the changed code', len(covers), test))
        elif (used := triage.used_by(covers, definitions)) & changed.keys():
            chosen.append(('what uses it', len(used), test))
    chosen.sort(key=lambda item: item[:2])
    return [(heading, test) for heading, _, test in chosen]


def run(tests, result):
    """Run the tests, printing a line for each heading."""
    start = time.perf_counter()
    for heading, group in itertools.groupby(tests, key=lambda item: item[0]):
        group = [test for _, test in group]
        before, failed = time.perf_counter(), len({f.test for f in result.failed})
        for test in group:
            if not result.shouldStop:
                test.run(result)
        failed = len({f.test for f in result.failed}) - failed
        print(f'{heading:18} {len(group):3} tests  {time.perf_counter() - before:5.1f} s'
              + (f'  {failed} failed' if failed else ''), flush=True)
    return time.perf_counter() - start


def report(result, changed, definitions, verbose):
    """Print the failures under their verdicts, the most basic code first."""
    size = {f.test: len(triage.used_by(f.covers, definitions)) for f in result.failed}
    for verdict in (not_acceptable, undecided, acceptable):
        group = {}
        for f in sorted(result.failed, key=lambda f: size[f.test]):
            if f.verdict == verdict:
                group.setdefault(f.test, []).append(f)
        if not group:
            continue
        print(f'\n{verdict}: {advice[verdict]} ({len(group)} test{"s" * (len(group) > 1)})')
        for i, (test, failures) in enumerate(group.items()):
            count = f' ({len(failures)} of {result.cases[test]} cases)' if test in result.cases else ''
            print(f'\n  {test}{count}')
            if i >= 12 and not verbose:
                continue
            for f in failures if verbose else failures[:1]:
                lines = f.message.splitlines() or ['']
                print('\n'.join(f'      {line[:200]}' for line in (lines if verbose else lines[:4])))
                print(f'      {f.trace}' + (f'  [{f.case[:120]}]' if f.case else ''))
            print(f'      {failures[0].reason}')
    if names := triage.look_first(result.failed, changed, definitions):
        print(f'\nLook first at: {triage.listed(names)}')
    if names := triage.undeclared(result.failed, changed, definitions):
        print(f'\nIf the new behaviour is what you want, declare it:\n  .venv/bin/python test --intended '
              + ' '.join(sorted(map(triage.short, names))))


def main():
    parser = argparse.ArgumentParser(usage=__doc__.partition('Usage: ')[2], add_help=False)
    parser.add_argument('words', nargs='*')
    parser.add_argument('--changed', action='store_true')
    parser.add_argument('--intended', nargs='+', default=[])
    parser.add_argument('--accept', action='store_true')
    parser.add_argument('-x', action='store_true')
    parser.add_argument('-v', action='store_true')
    parser.add_argument('-h', '--help', action='store_true')
    args = parser.parse_args()
    if args.help:
        return print(__doc__)
    if args.accept and (args.words or args.changed or args.x):
        sys.exit('--accept needs a run of all the tests.')

    try:
        definitions = triage.scan()
        import support  # Imports transformer.py.
    except Exception:
        traceback.print_exc()
        sys.exit(f'\nVerdict: {not_acceptable}. The code cannot be loaded.')
    baseline = support.Case.baseline
    changed = triage.changes(baseline['definitions'], triage.fingerprints(definitions))
    known = {**baseline['definitions'], **definitions}
    try:
        intended = {name for given in args.intended for name in
                    ([n for n in known | changed if n.startswith('environment.')] if given == 'environment'
                     else [triage.full_name(given, known)])}
    except LookupError as error:
        sys.exit(f'--intended: {error}')

    def stops(failure):
        [failure] = triage.judge([failure], changed, intended, definitions)
        return args.x and failure.verdict != acceptable
    result = Result(known, stops)

    if not baseline['definitions']:
        print('There is no baseline yet, so everything counts as new.\n')
    elif changed:
        print(f'Changed since the baseline of {baseline["date"]}:')
        for name, change in changed.items():
            print(f'  {triage.short(triage.describe(name, change))}'
                  + ('  (intended)' if name in intended else ''))
        print()
    for name in sorted(intended - changed.keys()):
        print(f'{triage.short(name)} is declared as intended, but has not changed.\n')

    tests = list(triage.each_test(unittest.defaultTestLoader.discover(str(triage.folder))))
    chosen = select(tests, args.words, changed if args.changed else None, definitions, result.full_name)
    if not chosen:
        sys.exit('No test matches.')
    seconds = run(chosen, result)

    triage.judge(result.failed, changed, intended, definitions)
    verdicts = {f.verdict for f in result.failed}
    report(result, changed, definitions, args.v)
    for bug in result.bugs:
        print(f'\nKnown bug, still there: {bug}')
    for test in result.fixed:
        print(f'\nFixed: {test} passes now. Remove its @known_bug line.')

    failed = len({f.test for f in result.failed})
    print(f'\n{result.testsRun} tests with {sum(result.cases.values()):,} cases in {seconds:.0f} s: '
          + (f'{failed} failed.' if failed else 'all passed.' if not result.bugs else
             f'all passed but {len(result.bugs)} known bug{"s" * (len(result.bugs) > 1)}.'))
    mixed = not triage.is_current(definitions)
    if mixed:
        status = (f'Verdict: {undecided}. The code was edited during this run, so the results mix two '
                  'versions. Run it again.')
    elif not_acceptable in verdicts:
        status = f'Verdict: {not_acceptable}.'
    elif undecided in verdicts:
        status = f'Verdict: {undecided}. Declare the changes that were intended and fix the others.'
    elif acceptable in verdicts:
        status = f'Verdict: {acceptable}.'
    else:
        status = ''
    blocked = mixed or bool(verdicts - {acceptable}) or bool(result.fixed)

    if args.accept:
        by_hand = sorted({f.test for f in result.failed if not f.recorded})
        if blocked:
            status += ' Nothing was recorded.'
        elif by_hand:
            status += (' Nothing was recorded: first change what these tests expect by hand, and '
                       'reference.py if a formula changed:\n  ' + '\n  '.join(by_hand))
            blocked = True
        else:
            triage.save_baseline(definitions, support.Case.new_values)
            status += f' Recorded the present state in {triage.baseline_file.name}.'
    elif verdicts == {acceptable} and not blocked:
        status += (' When the change is complete: update formulas and expectations by hand, then run '
                   'again with --accept as well.')
    elif changed and not verdicts and not blocked and len(chosen) == len(tests):
        status += 'When the change is complete, record it with --accept.'
    print(status.strip())
    return blocked


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit('\nStopped.')
