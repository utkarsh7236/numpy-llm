"""Decide which test failures are acceptable.

When the code changes, some tests should fail. Whether a failure is fine follows from the
test's label (@invariant or @design, see support.py) and from what changed. baseline.json has
a fingerprint of every function, setting and script in the last accepted state, so the changed
ones are known, and so is all the code that uses them.

  failing test   the code it covers              verdict
  -------------  ------------------------------  ---------------------------------------------
  invariant      changed or not                  NOT ACCEPTABLE  no design breaks these laws
  design         has not changed                 NOT ACCEPTABLE  something else broke it
  design         changed, and was declared       ACCEPTABLE      bring the test up to date
  design         changed, but not declared       UNDECIDED       a mistake looks like a choice
  either         crashed or never finished       NOT ACCEPTABLE
  invariant      no longer fits the test's call  UNDECIDED       the law was not checked
  (none yet)     is new                          UNDECIDED       nothing checks it

Changes are declared with --intended. Declaring a function does not excuse other functions:
if something undeclared changed too and fails design tests of its own, tests that depend on
both stay undecided.
"""

import ast
import dataclasses
import datetime
import dis
import hashlib
import json
import platform
import re
import unittest
from importlib import metadata
from pathlib import Path

folder = Path(__file__).resolve().parent
root = folder.parent  # The project under test.
baseline_file = folder / 'baseline.json'

acceptable, undecided, not_acceptable = 'ACCEPTABLE', 'UNDECIDED', 'NOT ACCEPTABLE'


class RecordedValueChanged(AssertionError):
    """A value differs from the one in baseline.json, or is not there yet (new)."""

    def __init__(self, message, new=False):
        super().__init__(message)
        self.new = new


class OutOfTime(Exception):
    """A test hit its time limit."""


class Unchecked(AssertionError):
    """No test looks at some of the code."""


# What the project defines -------------------------------------------------------

@dataclasses.dataclass
class Definition:
    kind: str  # function, class, setting, import, main (the __main__ block) or script
    text: str  # Without comments, docstrings and layout, so that only real changes count.
    uses: set  # Full names of what it mentions.


def sources(project=root):
    """The project's Python files and shell scripts."""
    return sorted(p for pattern in ('*.py', '*.sh', '*.pbs') for p in project.glob(pattern))


def scan(project=root):
    """Return {full name: Definition}, e.g. for transformer.softmax and train.sh."""
    found = {}
    for path in sources(project):
        text = path.read_text(encoding='utf-8')
        if path.suffix == '.py':
            found.update(scan_python(path.stem, text))
        else:  # Comments start with '# ' here. '#PBS' lines are instructions.
            lines = [line for line in text.splitlines() if not re.match(r'\s*#(\s|$)', line)]
            found[path.name] = Definition('script', ' '.join(' '.join(lines).split()), set())
    return found


def scan_python(module, source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if (isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef))
                and ast.get_docstring(node) is not None):
            del node.body[0]
    found, modules = {}, {}  # modules: local name -> imported module

    def add(name, kind, *nodes, owner=None, uses=()):
        found[f'{module}.{name}'] = Definition(
            kind, '\n'.join(ast.unparse(node) for node in nodes),
            set(uses).union(*(references(node, module, owner, modules) for node in nodes)))

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.asname or alias.name.split('.')[0]
                modules[name] = alias.name
                add(name, 'import', node)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                add(alias.asname or alias.name, 'import', node, uses=[f'{node.module}.{alias.name}'])
        elif isinstance(node, ast.FunctionDef):
            add(node.name, 'function', node)
        elif isinstance(node, ast.ClassDef):
            methods = [n for n in node.body if isinstance(n, ast.FunctionDef)]
            for method in methods:
                add(f'{node.name}.{method.name}', 'function', method, owner=node.name)
            add(node.name, 'class', *node.bases, *(n for n in node.body if n not in methods),
                uses=[f'{module}.{node.name}.{method.name}' for method in methods])
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in getattr(node, 'targets', None) or [node.target]:
                for name in (n.id for n in ast.walk(target) if isinstance(n, ast.Name)):
                    add(name, 'setting', node.value)
        elif isinstance(node, ast.If) and '__name__' in ast.unparse(node.test):
            add('__main__', 'main', node)
        else:  # Any other statement that runs on import.
            add(f'line {node.lineno}', 'setting', node)
    return found


def references(node, module, owner, modules):
    """Full names of what node mentions, except its own arguments and variables."""
    inside = list(ast.walk(node))
    own = {n.arg for n in inside if isinstance(n, ast.arg)}
    own |= {n.id for n in inside if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    own |= {n.name for n in inside if isinstance(n, ast.FunctionDef) and n is not node}
    used = {f'{module}.{n.id}' for n in inside if isinstance(n, ast.Name) and n.id not in own}
    for n in inside:
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
            if n.value.id == 'self' and owner:
                used.add(f'{module}.{owner}.{n.attr}')
            elif n.value.id in modules:
                used.add(f'{modules[n.value.id]}.{n.attr}')
    if isinstance(node, ast.FunctionDef):  # Defaults such as dtype=dtype belong to the module.
        for default in filter(None, node.args.defaults + node.args.kw_defaults):
            used |= {f'{module}.{n.id}' for n in ast.walk(default) if isinstance(n, ast.Name)}
    return used


def used_by(names, definitions):
    """names and everything they use, directly or through other definitions."""
    seen, queue = set(), list(names)
    while queue:
        name = queue.pop()
        if name not in seen:
            seen.add(name)
            if name in definitions:
                queue += definitions[name].uses
    return seen


def full_name(name, known):
    """'gelu' -> 'transformer.gelu'. Other modules can be left out if the name is unique."""
    if name in known:
        return name
    matches = [k for k in known if k == f'transformer.{name}']
    matches = matches or [k for k in known if k.endswith(f'.{name}')]
    if len(matches) != 1:
        raise LookupError(f'{name} is ' + (f'one of {", ".join(sorted(matches))}' if matches
                                           else 'not a function, setting or script here'))
    return matches[0]


# The baseline -------------------------------------------------------------------

def fingerprints(definitions):
    """What baseline.json keeps of each definition: short settings as they are, else a hash."""
    kept = {'environment.python': '.'.join(platform.python_version_tuple()[:2]),
            'environment.numpy': metadata.version('numpy')}
    for name, d in definitions.items():
        short = d.kind in ('setting', 'import') and len(d.text) <= 60
        kept[name] = d.text if short else '#' + hashlib.sha256(d.text.encode()).hexdigest()[:12]
    return kept


def changes(old, new):
    """{name: (old, new)} for every fingerprint that differs. None stands for a missing one."""
    return {name: (old.get(name), new.get(name)) for name in sorted({*old, *new})
            if old.get(name) != new.get(name)}


def is_current(definitions):
    """Whether these are still the definitions on disk."""
    try:
        return fingerprints(scan()) == fingerprints(definitions)
    except SyntaxError:  # In the middle of an edit.
        return False


def describe(name, change):
    old, new = change
    if old is None:
        return f'{name} (new)'
    if new is None:
        return f'{name} (removed)'
    return name if '#' in (old[0], new[0]) else f'{name}: {old} -> {new}'


def load_baseline(path=baseline_file):
    if not path.exists():
        return dict(date='never', definitions={}, recorded={})
    return json.loads(path.read_text(encoding='utf-8'))


def save_baseline(definitions, recorded, path=baseline_file):
    """Write one entry per line, so that a diff shows what was accepted."""
    def dump(item, indent, depth):
        if depth == 0 or not isinstance(item, dict):
            return json.dumps(item, ensure_ascii=False)
        rows = [f'{indent} {json.dumps(key)}: {dump(value, indent + " ", depth - 1)}'
                for key, value in sorted(item.items())]
        return '{\n' + ',\n'.join(rows) + f'\n{indent}}}'
    state = dict(date=datetime.date.today().isoformat(), definitions=fingerprints(definitions),
                 recorded=recorded)
    path.write_text(dump(state, '', 3) + '\n', encoding='utf-8')


# Judging ------------------------------------------------------------------------

def each_test(suite):
    """The single tests in nested unittest suites."""
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from each_test(item)
        else:
            yield item


@dataclasses.dataclass
class Failure:
    test: str  # For example test_operations.Softmax.test_formula
    kind: str  # invariant or design
    covers: set  # Full names of the definitions under test.
    origin: str  # See origin().
    message: str
    trace: str = ''
    case: str = ''  # The subTest arguments.
    recorded: bool = False  # --accept can update what the test expects.
    new: bool = False  # There was nothing to compare with yet.
    verdict: str = ''
    reason: str = ''


def origin(error, trace, test=None):
    """How a test failed.

    check: a comparison failed, or the code refused its input with a raise statement or an exit
    crash: the code itself hit an error
    call:  the test does not fit the code: a name is gone, or arguments or results differ,
           including those of the functions that the test puts in the place of others
    time:  no result within the time limit
    none:  there is no test yet
    """
    if isinstance(error, OutOfTime):
        return 'time'
    if isinstance(error, Unchecked):
        return 'none'
    if isinstance(error, (AssertionError, SystemExit)):
        return 'check'
    names = {path.name for path in sources() if path.suffix == '.py'}
    last = None  # The innermost step in the project's code, unless it called back into the test.
    while trace is not None:
        path = Path(trace.tb_frame.f_code.co_filename)
        if path.parent == folder:
            last = None
        elif path.name in names:
            last = trace
        trace = trace.tb_next
    # Python's message for wrong arguments starts with the full name of the function.
    own = tuple(f'{c.__name__}.' for c in type(test).__mro__)
    if last is None or isinstance(error, TypeError) and str(error).startswith(own):
        return 'call'
    # Looks at the bytecode, because the source file may have been edited in the meantime.
    operation = dis.opname[last.tb_frame.f_code.co_code[last.tb_lasti]]
    return 'check' if operation == 'RAISE_VARARGS' else 'crash'


def judge(failures, changed, intended, definitions):
    """Set the verdict and reason of every failure. changed and intended are full names."""
    changed, intended = set(changed), set(intended)
    environment = {name for name in changed if name.startswith('environment.')}
    # Changed, not declared, and failing design tests of their own: maybe changed by mistake.
    suspects = {name for f in failures if f.kind == 'design' and not f.new
                for name in f.covers & changed} - intended

    def verdict(f):
        # A test without names in its label looks at all of the code.
        used = used_by(f.covers, definitions) & changed if f.covers else changed
        if f.origin == 'time':
            return not_acceptable, 'it never finished'
        if f.origin == 'crash':
            return not_acceptable, 'the code crashed'
        if f.origin == 'none':
            return undecided, 'write a test for it, with its name in the label'
        if f.new:
            return acceptable, 'this is its first value: check that it makes sense'
        if f.kind == 'invariant':
            if f.origin != 'call' or not used:
                return not_acceptable, 'this has to hold for any design'
            if f.covers and f.covers <= intended and not f.covers & definitions.keys():
                return acceptable, f'{listed(f.covers)} is gone: delete the test'
            return undecided, (f'the test does not fit the new {listed(used)}: adapt its call. '
                               'What it checks still has to hold')
        used |= environment
        if not used:
            return not_acceptable, 'nothing it covers has changed, so something else broke it' + (
                '. If you changed the test itself, delete its entry in baseline.json' if f.recorded else '')
        if used & suspects or not used & intended:
            return undecided, f'it depends on {listed(used & suspects or used)}'
        return acceptable, f'it follows from {listed(used & intended)}'

    for f in failures:
        f.verdict, f.reason = verdict(f)
    return failures


def undeclared(failures, changed, definitions):
    """The changed names that the undecided design tests ask about, for --intended."""
    names = set()
    for f in failures:
        if f.verdict == undecided and f.kind == 'design':
            own = f.covers & set(changed)
            names |= own or (used_by(f.covers, definitions) & set(changed)
                             or {name for name in changed if name.startswith('environment.')})
    return names


def look_first(failures, changed, definitions):
    """The likeliest causes: changed code that failing tests use, or else the most basic code."""
    failures = [f for f in failures if f.verdict == not_acceptable]
    count = {}
    for f in failures:
        for name in used_by(f.covers, definitions) & set(changed):
            count[name] = count.get(name, 0) + 1
    if count:
        return sorted(name for name in count if count[name] == max(count.values()))
    failing = {name for f in failures for name in f.covers}
    return sorted(name for name in failing
                  if not (used_by({name}, definitions) - {name}) & failing)


def listed(names):
    return ', '.join(sorted(short(name) for name in names))


def short(name):
    return name.removeprefix('transformer.')
