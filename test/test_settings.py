"""The settings, how the functions are called, and rules for all of the code."""

import ast
import importlib
import inspect
import re
import unittest
from pathlib import Path

from support import Case, design, invariant, root

import triage


def plain(value):
    """A setting in a form that JSON can hold and that is the same on every machine."""
    if isinstance(value, Path):
        return f'<project>/{value.relative_to(root)}'
    if isinstance(value, re.Pattern):
        return value.pattern
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value.__name__ if callable(value) else value


class Recorded(Case):
    def compare(self, kind, describe):
        """Compare describe(object) with the recorded one for every definition of a kind."""
        found = {name: d for name, d in triage.scan().items() if d.kind == kind}
        for name in sorted({*found, *self.baseline['recorded'].get(self.id(), {})}):
            with self.subTest(covers=name):
                self.assertIn(name, found, 'it is gone')
                module, *path = name.split('.')
                item = importlib.import_module(module)
                for part in path:
                    item = getattr(item, part)
                self.recorded(**{name: describe(item)})

    @design()
    def test_settings(self):
        """The value of every setting."""
        self.compare('setting', plain)

    @design()
    def test_signatures(self):
        """The arguments of every function and their defaults."""
        self.compare('function', lambda f: str(inspect.signature(f)).replace(f'{root}/', ''))


class Rules(Case):
    @invariant()
    def test_every_function_has_a_test(self):
        """New code needs a test that names it in its label, and every label a real name."""
        definitions = triage.scan()
        known = {**self.baseline['definitions'], **definitions}
        covered = set()
        for test in triage.each_test(unittest.defaultTestLoader.discover(str(triage.folder))):
            method = getattr(test, test._testMethodName)
            self.assertTrue(hasattr(method, 'kind'), f'{test.id()} needs @invariant or @design')
            covered |= {triage.full_name(name, known) for name in method.covers if name != 'triage'}
        missing = [name for name, d in definitions.items()
                   if d.kind in ('function', 'main', 'script') and name not in covered]
        if missing:
            raise triage.Unchecked(f'no test names {", ".join(missing)}')

    @invariant()
    def test_model_code_can_move_to_jax(self):
        """The rule in notes.md: JAX has no a[i] = ..., a += ..., out= or np.add.at()."""
        definitions = triage.scan()
        model = triage.used_by(['transformer.forward', 'transformer.cross_entropy',
                                'transformer.backward', 'transformer.adam'], definitions)
        tree = ast.parse((root / 'transformer.py').read_text(encoding='utf-8'))
        for function in tree.body:
            name = f'transformer.{getattr(function, "name", "")}'
            if name not in model or not isinstance(function, ast.FunctionDef):
                continue
            with self.subTest(covers=name):
                self.assertEqual([f'line {node.lineno}: {ast.unparse(node)}'
                                  for node in ast.walk(function) if self.changes_an_array(node)], [])

    @staticmethod
    def changes_an_array(node):
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            # A text key means a dictionary, such as grads['E'] = ...
            return not (isinstance(node.slice, ast.JoinedStr)
                        or isinstance(getattr(node.slice, 'value', None), str))
        return (isinstance(node, ast.AugAssign)
                or isinstance(node, ast.Call) and any(keyword.arg == 'out' for keyword in node.keywords)
                or isinstance(node, ast.Attribute) and node.attr in ('at', 'put', 'fill', 'copyto'))
