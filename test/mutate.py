"""Test the tests: plant one small error at a time in a copy of the code and see if they notice.

Usage: .venv/bin/python test/mutate.py [name ...] [-j JOBS] [--declared]

  name ...    only errors in these functions, settings, scripts or files
  -j JOBS     how many copies to test at a time (default 8)
  --declared  announce every error with --intended, as if you had changed that function on
              purpose, and list the errors that would then be judged acceptable

The errors are slips of the kind people make: + for -, a missing term or factor, < for <=, a
wrong constant, axis or variable, swapped arguments, a forgotten .T, condition, line or word.
Every error that no test noticed is printed. It is either a gap in the tests or an edit that
makes no difference. All of the code takes about 7,000 runs, so give names after a change.
"""

import argparse
import ast
import concurrent.futures
import itertools
import os
import queue
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import triage

operators = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult,
             ast.FloorDiv: ast.Mult, ast.Mod: ast.FloorDiv, ast.Pow: ast.Mult, ast.LShift: ast.RShift,
             ast.And: ast.Or, ast.Or: ast.And, ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE,
             ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.Is: ast.IsNot, ast.IsNot: ast.Is,
             ast.In: ast.NotIn, ast.NotIn: ast.In}
names = [('max', 'min'), ('sum', 'mean'), ('any', 'all'), ('zeros', 'ones'), ('zeros_like', 'ones_like'),
         ('exp', 'log'), ('sin', 'cos'), ('tanh', 'sin'), ('tril', 'triu'), ('strip', 'lstrip'),
         ('startswith', 'endswith'), ('float32', 'float64')]
names = {a: b for pair in names for a, b in (pair, pair[::-1])}
words = {'&&': '||', '||': '&&', '-f': '-d', '-x': '-d', 'exec': '', '!': ''}


# Planting errors ----------------------------------------------------------------

def errors(path):
    """Yield (definition, line number, new source) for every small error in a file."""
    source = path.read_text(encoding='utf-8')
    if path.suffix != '.py':
        yield from script_errors(path.name, source)
        return
    tree = ast.parse(source)
    for name, node in definitions(tree):
        variables = local_names(node)
        for parent, field, i, child in children(node):
            for new in replacements(child, parent, field, variables):
                with replaced(parent, field, i, new):
                    try:
                        text = ast.unparse(tree)
                    except ValueError:  # Python 3.11 cannot write every f-string.
                        continue
                line = getattr(child, 'lineno', getattr(parent, 'lineno', node.lineno))
                yield f'{path.stem}.{name}', line, text


def definitions(tree):
    """Yield (name, node) for the functions, methods, settings and the __main__ block."""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            yield node.name, node
        elif isinstance(node, ast.ClassDef):
            for method in node.body:
                yield f'{node.name}.{getattr(method, "name", "")}', method
        elif isinstance(node, ast.Assign):
            yield ast.unparse(node.targets[0]), node
        elif isinstance(node, ast.If):
            yield '__main__', node


def local_names(node):
    """The arguments and variables of a function, in order of appearance."""
    found = [n.arg if isinstance(n, ast.arg) else n.id for n in ast.walk(node)
             if isinstance(n, ast.arg) or isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
    return list(dict.fromkeys(found)) if isinstance(node, ast.FunctionDef) else []


def children(node):
    """Every (parent, field, position in a list or None, node) below a node, except docstrings
    and flush=True, which only makes text appear sooner."""
    found = []
    for field, value in ast.iter_fields(node):
        for i, child in enumerate(value) if isinstance(value, list) else [(None, value)]:
            if (isinstance(child, ast.AST) and getattr(child, 'arg', '') != 'flush'
                    and not (isinstance(child, ast.Expr) and isinstance(child.value, ast.Constant))):
                found += [(node, field, i, child), *children(child)]
    return found


class replaced:
    """Puts a new node in the place of another one for a while. None leaves the place empty."""

    def __init__(self, parent, field, i, new):
        self.parent, self.field, self.old = parent, field, getattr(parent, field)
        self.new = new if i is None else [*self.old[:i], *([] if new is None else [new]), *self.old[i + 1:]]

    def __enter__(self):
        setattr(self.parent, self.field, self.new)

    def __exit__(self, *_):
        setattr(self.parent, self.field, self.old)


def replacements(node, parent, field, variables):
    """Yield what could wrongly be in the place of a node. None means that it is missing."""
    if isinstance(getattr(node, 'ctx', None), (ast.Store, ast.Del)) or isinstance(parent, ast.arguments) \
            and not isinstance(node, ast.Constant):
        return
    if type(node) in operators:
        yield operators[type(node)]()
    elif isinstance(node, ast.stmt):
        if not isinstance(node, (ast.Pass, ast.Import, ast.FunctionDef)):
            yield ast.Pass()
    elif isinstance(node, ast.keyword):
        yield None
    elif isinstance(node, ast.expr):
        yield from expressions(node, parent, variables)
        if field in ('test', 'ifs'):
            yield ast.UnaryOp(ast.Not(), node)
        if field in ('args', 'elts', 'ifs', 'decorator_list', 'values') and not isinstance(parent, ast.Dict):
            yield None
        if isinstance(parent, ast.ExceptHandler):
            yield ast.Tuple([], ast.Load())  # Catches nothing.
        if isinstance(parent, ast.Slice):
            yield None


def expressions(node, parent, variables):
    if isinstance(node, ast.BinOp):
        yield node.left  # The other term or factor is missing.
        yield node.right
        if not isinstance(node.op, (ast.Add, ast.Mult)):
            yield ast.BinOp(node.right, node.op, node.left)
    elif isinstance(node, ast.UnaryOp):
        yield node.operand
    elif isinstance(node, ast.IfExp):
        yield node.body
        yield node.orelse
    elif isinstance(node, ast.Constant):
        yield from constants(node.value)
    elif isinstance(node, ast.FormattedValue) and node.format_spec:
        spec = ast.unparse(node.format_spec)[2:-1]
        if new := re.sub(r'\d', lambda digit: str((int(digit[0]) + 1) % 10), spec, count=1):
            yield ast.FormattedValue(node.value, node.conversion, ast.JoinedStr([ast.Constant(new)]))
    elif isinstance(node, ast.Name):
        if node.id in names:
            yield ast.Name(names[node.id])
        if node.id in variables and len(variables) > 1:  # Another variable of the function.
            yield ast.Name(variables[(variables.index(node.id) + 1) % len(variables)])
    elif isinstance(node, ast.Attribute):
        if node.attr in names:
            yield ast.Attribute(node.value, names[node.attr])
        if node.attr == 'T':
            yield node.value
    elif isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute):
            yield node.func.value  # The method call is missing.
        if node.args:
            yield node.args[0]  # The function is missing.
        for args in swaps(node.args):
            yield ast.Call(node.func, args, node.keywords)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for elts in swaps(node.elts):
            yield type(node)(elts, ast.Load())
    elif isinstance(node, ast.Dict):
        for i in range(len(node.keys)):
            yield ast.Dict(node.keys[:i] + node.keys[i+1:], node.values[:i] + node.values[i+1:])


def constants(value):
    if isinstance(value, bool):
        yield ast.Constant(not value)
    elif isinstance(value, int):
        yield ast.Constant(value + 1)
    elif isinstance(value, float):
        yield ast.Constant(value * 1.1)
    elif isinstance(value, (str, bytes)):
        yield ast.Constant(value + type(value)(*([b'x'] if isinstance(value, bytes) else ['x'])))


def swaps(items):
    """The list with two neighbours swapped, for every pair of neighbours."""
    for i in range(len(items) - 1):
        yield [*items[:i], items[i + 1], items[i], *items[i + 2:]]


def script_errors(name, source):
    """Leave out or change a line, or a word of it. Comments start with '# '."""
    lines = source.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if re.match(r'\s*(#(?!PBS)|$)', line):
            continue
        found = list(re.finditer(r'\S+', line))
        new = [''] + [line[:w.start()] + words.get(w[0], '') + line[w.end():] for w in found]
        for text in dict.fromkeys(new):
            yield name, i + 1, ''.join(lines[:i] + [text] + lines[i + 1:])


# Running the tests --------------------------------------------------------------

def copy_project(folder):
    """Copy the code and the tests."""
    (folder / 'test').mkdir(parents=True)
    for path in triage.sources():
        shutil.copy(path, folder)
    for path in [*triage.folder.glob('*.py'), triage.baseline_file]:
        shutil.copy(path, folder / 'test')
    return folder


def run_tests(folder, *arguments):
    """Run the tests of a copy where broken code can do no harm: without PBS, a network or
    more than 8 GB of memory. Returns the exit status, or None if it never ended, and the output."""
    path = [p for p in os.environ['PATH'].split(':') if not (Path(p) / 'qsub').exists()]
    nowhere = 'http://127.0.0.1:9'
    environment = dict(os.environ, PATH=':'.join(path), http_proxy=nowhere, https_proxy=nowhere,
                       OPENBLAS_NUM_THREADS='1', TMPDIR=str(folder.parent))

    def limit():
        os.nice(10)
        resource.setrlimit(resource.RLIMIT_AS, (8 << 30, 8 << 30))
    process = subprocess.Popen([sys.executable, '-B', 'test', *arguments], cwd=folder, env=environment,
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, errors='replace', start_new_session=True, preexec_fn=limit)
    try:
        output, _ = process.communicate(timeout=900)
        return process.returncode, output
    except subprocess.TimeoutExpired:
        return None, ''
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)  # Also whatever the tests left behind.
        except ProcessLookupError:
            pass
        process.wait()


def difference(old, new, around=40):
    """The part of the first line that differs, before and after."""
    old, new = next((pair for pair in itertools.zip_longest(old.splitlines(), new.splitlines(), fillvalue='')
                     if pair[0] != pair[1]))
    start = len(os.path.commonprefix([old, new]))
    end = len(os.path.commonprefix([old[start:][::-1], new[start:][::-1]]))
    return [line[max(start - around, 0):max(len(line) - end, start) + around].strip() for line in (old, new)]


def main():
    parser = argparse.ArgumentParser(usage=__doc__.partition('Usage: ')[2], add_help=False)
    parser.add_argument('names', nargs='*')
    parser.add_argument('-j', type=int, default=8)
    parser.add_argument('--declared', action='store_true')
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as temporary:
        first = copy_project(Path(temporary) / '0/project')
        status, output = run_tests(first, '--accept')
        if status != 0:
            sys.exit(f'{output}\nThe tests have to pass before errors are planted.')
        folders = queue.Queue()
        folders.put(first)
        for n in range(1, args.j):
            folders.put(Path(shutil.copytree(first, Path(temporary) / f'{n}/project')))

        known = triage.scan(first)
        wanted = {name if name.endswith(('.py', '.sh', '.pbs')) else triage.full_name(name, known)
                  for name in args.names}
        planted = []
        for path in triage.sources(first):
            old = path.read_text(encoding='utf-8')
            if path.suffix == '.py':
                old = ast.unparse(ast.parse(old))
            for name, line, new in errors(path):
                if new != old and (not wanted or wanted & {name, path.name}):
                    planted.append((name, path.name, line, old, new))

        def test(error):
            name, file, line, old, new = error
            folder = folders.get()
            try:
                original = (folder / file).read_text(encoding='utf-8')
                (folder / file).write_text(new, encoding='utf-8')
                status, output = run_tests(folder, '--changed', '-x', *(['--intended', name] * args.declared))
                (folder / file).write_text(original, encoding='utf-8')
            finally:
                folders.put(folder)
            before, after = difference(old, new)
            shown = f'{file}:{line}  {name}\n    - {before}\n    + {after}'
            if status is None:
                return 'never ended', shown
            if status != 0:
                return 'noticed', shown
            return 'acceptable' if triage.acceptable in output else 'not noticed', shown

        counts = {}
        with concurrent.futures.ThreadPoolExecutor(args.j) as pool:
            for n, (outcome, shown) in enumerate(pool.map(test, planted), 1):
                counts[outcome] = counts.get(outcome, 0) + 1
                if outcome != 'noticed':
                    print(f'{outcome}: {shown}', flush=True)
                if n % 100 == 0:
                    print(f'{n:,} of {len(planted):,}', file=sys.stderr, flush=True)
    print(f'\n{len(planted):,} errors planted: '
          + ', '.join(f'{count:,} {outcome}' for outcome, count in sorted(counts.items())))


if __name__ == '__main__':
    main()
