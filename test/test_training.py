"""The learning rate, Adam, the training loop, its self-check, and transformer.py as a program."""

import contextlib
import io
import itertools
import json
import os
import re
import runpy
import signal
import subprocess
import sys
import threading
import types
from unittest import mock

from support import (Case, Interrupt, design, dtypes, grid, invariant, known_bug, precision,
                     scratch_project)

import numpy as np

import reference
import transformer as t


class LearningRate(Case):
    @design('learning_rate_at')
    def test_formula(self):
        for eta, t_w, t_max, floor in [(0.003, 200, 35_000, 0.1), (1, 5, 50, 0), (2, 1, 7, 1)]:
            self.set(t, learning_rate=eta, warmup_steps=t_w, n_iterations=t_max, min_lr_fraction=floor)
            for step in {0, 1, t_w - 1, t_w, t_w + 1, t_max // 2, t_max - 1, t_max}:
                with self.subTest(eta=eta, step=step):
                    self.assertClose(t.learning_rate_at(step),
                                     reference.learning_rate(step, eta, t_w, t_max, floor))

    @invariant('learning_rate_at')
    def test_every_step_gets_a_usable_rate(self):
        """Also in a run shorter than the warmup. A numpy number would turn float32 into float64."""
        for t_max in (5, 20, 21, 60):
            self.set(t, learning_rate=0.5, warmup_steps=20, n_iterations=t_max, min_lr_fraction=0.1)
            for step in range(1, t_max + 1):
                with self.subTest(t_max=t_max, step=step):
                    rate = t.learning_rate_at(step)
                    self.assertIs(type(rate), float)
                    self.assertTrue(0 <= rate <= 0.5, rate)
                    self.assertTrue(rate > 0 or step == t_max, 'a lost step')


class Adam(Case):
    @design('adam')
    def test_formula(self):
        """Six steps with changing gradients, down to sizes where the 1e-8 matters."""
        self.set(t, learning_rate_at=lambda step: 0.1 / step)
        for case in grid(scale=(0, 1e-9, 1, 1e6), dtype=dtypes):
            with self.subTest(**case):
                dtype = case['dtype']
                p = {'a': self.normal(3, dtype=dtype), 'b': self.normal(2, 4, dtype=dtype)}
                start = p
                m = v = {name: np.zeros_like(w) for name, w in p.items()}
                gradients = [{name: self.normal(*w.shape, dtype=dtype, scale=case['scale'])
                              for name, w in p.items()} for _ in range(6)]
                for step, grads in enumerate(gradients, 1):
                    p, m, v = t.adam(p, grads, m, v, step)
                for name in start:
                    expected = [reference.adam(float(start[name][i]), [float(g[name][i]) for g in gradients],
                                               [0.1 / step for step in range(1, 7)])
                                for i in np.ndindex(start[name].shape)]
                    self.assertClose(p[name].ravel(), expected, precision[dtype])

    @invariant('adam')
    def test_finds_a_minimum(self):
        self.set(t, learning_rate_at=lambda step: 0.02)
        target, p = self.normal(5), {'w': np.zeros(5)}
        m = v = {'w': np.zeros(5)}
        for step in range(1, 1001):
            p, m, v = t.adam(p, {'w': p['w'] - target}, m, v, step)
        self.assertLess(np.abs(p['w'] - target).max(), 0.02)


class Evaluate(Case):
    @invariant('evaluate')
    def test_chunks_do_not_change_the_mean(self):
        """Not even when the last chunk is smaller than the others."""
        p = self.network()
        x, y = self.tokens(5, 3), self.tokens(5, 3)
        expected = np.mean([t.cross_entropy(t.forward(x[i:i+1], p)[0], y[i:i+1])[0] for i in range(5)])
        for chunk in range(1, 8):
            with self.subTest(chunk=chunk):
                loss = t.evaluate(p, x, y, chunk)
                self.assertClose(loss, expected)
                self.assertIs(type(loss), float)


class Threads(Case):
    """Rows of a batch or evaluation chunk shared among threads (n_threads)."""

    @invariant('split_rows')
    def test_slices_cover_every_row_once(self):
        for start, n, parts in itertools.product((0, 3), range(1, 20), range(1, 22)):
            with self.subTest(start=start, rows=n, parts=parts):
                slices = t.split_rows(start, start + n, parts)
                self.assertEqual(len(slices), min(parts, n))
                self.assertEqual([i for s in slices for i in range(s.start, s.stop)],
                                 list(range(start, start + n)))
                sizes = [s.stop - s.start for s in slices]
                self.assertLessEqual(max(sizes) - min(sizes), 1)
                self.assertGreater(min(sizes), 0)

    @invariant('loss_and_gradients', 'map_rows', 'thread_pool')
    def test_any_number_of_threads_gives_the_same_gradient(self):
        """As one pass over the whole batch: exactly with one thread, up to rounding with more,
        also when the rows do not split evenly or there are more threads than rows."""
        for dtype, tol in [(np.float64, 1e-12), (np.float32, 1e-5)]:
            p = self.network(T=6, dtype=dtype)
            x, y = self.tokens(5, 6), self.tokens(5, 6)
            logits, cache = t.forward(x, p)
            expected_loss, dlogits = t.cross_entropy(logits, y)
            expected = t.backward(dlogits, cache, p)
            for threads in (1, 2, 3, 5, 8):
                with self.subTest(dtype=np.dtype(dtype).name, threads=threads):
                    self.set(t, n_threads=threads)
                    loss, grads = t.loss_and_gradients(p, x, y)
                    self.assertEqual(sorted(grads), sorted(expected))
                    self.assertClose(loss, expected_loss, tol, 'loss')
                    for name in expected:
                        self.assertEqual(grads[name].dtype, dtype, name)
                        self.assertClose(grads[name], expected[name], tol, name)
                        if threads == 1:
                            np.testing.assert_array_equal(grads[name], expected[name])

    @invariant('evaluate', 'map_rows', 'thread_pool')
    def test_threads_do_not_change_the_mean(self):
        p = self.network()
        x, y = self.tokens(7, 3), self.tokens(7, 3)
        expected = np.mean([t.cross_entropy(t.forward(x[i:i+1], p)[0], y[i:i+1])[0] for i in range(7)])
        for threads, chunk in itertools.product((1, 2, 3, 16), (1, 3, 7, 9)):
            with self.subTest(threads=threads, chunk=chunk):
                self.set(t, n_threads=threads)
                self.assertClose(t.evaluate(p, x, y, chunk), expected)

    @invariant('map_rows', 'thread_pool')
    def test_an_error_in_a_thread_reaches_the_caller(self):
        """So a nonfinite value or Ctrl-C still ends training."""
        self.set(t, n_threads=3)

        def fails(rows):
            if rows.start == 2:
                raise Interrupt
            return rows.start
        with self.assertRaises(Interrupt):
            t.map_rows(fails, t.split_rows(0, 6, 3))
        self.assertEqual(t.map_rows(lambda rows: rows.start, t.split_rows(0, 6, 3)), [0, 2, 4])
        self.assertIs(t.thread_pool(3), t.thread_pool(3))

    @invariant('map_rows', 'thread_pool')
    def test_slices_run_at_the_same_time(self):
        """The point of the threads. With n_threads = 3, three slices have to be in progress
        at once to pass the barrier; done one after another, the first waits in vain."""
        for threads in (2, 3):
            with self.subTest(threads=threads):
                self.set(t, n_threads=threads)
                together = threading.Barrier(threads, timeout=10)
                self.assertEqual(t.map_rows(lambda rows: together.wait() >= 0, t.split_rows(0, 6, threads)),
                                 [True] * threads)
        with self.subTest(kind='design'):
            self.set(t, n_threads=1)
            on_main = t.map_rows(lambda rows: threading.current_thread() is threading.main_thread(),
                                 t.split_rows(0, 6, 1))
            self.assertEqual(on_main, [True])


class Train(Case):
    """train() on a tiny model. The training bytes are all 1 and the validation bytes all 2
    where a test has to tell the two apart."""

    ones, twos = np.full(100, 1, np.uint8), np.full(100, 2, np.uint8)

    def setUp(self):
        super().setUp()
        self.set(t, context_length=8, embedding_dim=12, hidden_dim=16, n_heads=2, batch_size=4,
                 layers=(('attention', 1), ('mlp', 1)), n_iterations=10, eval_interval=5,
                 eval_windows=6, warmup_steps=2, learning_rate=0.01, min_lr_fraction=0.1, seed=3,
                 progress_seconds=0)

    def train(self, train_data=ones, val_data=twos):
        """Return the results of train() and what it printed."""
        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.handles_interrupts():
            results = t.train(train_data, val_data)
        return *results, output.getvalue()

    def script_losses(self, validation, training=9.0):
        """Make evaluate() return the given validation losses in turn. Returns the weights
        it was given each time."""
        seen, losses = [], iter(validation)

        def evaluate(p, x, y):
            if (x == 1).all():
                return training
            self.assertTrue((x == 2).all())
            seen.append({name: w.copy() for name, w in p.items()})
            return next(losses)
        self.set(t, evaluate=evaluate)
        return seen

    def wrapped(self, name, before=None, after=None):
        """While active, call before(*arguments) ahead of t.name, and pass its result through
        after(number of the call, result)."""
        function, count = getattr(t, name), itertools.count(1)

        def wrapped(*args, **kwargs):
            if before:
                before(*args)
            result = function(*args, **kwargs)
            return after(next(count), result) if after else result
        return mock.patch.object(t, name, wrapped)

    def spoiled(self, name, value):
        """While active, the fourth call of t.name gives value as the loss or as one weight."""
        def after(n, result):
            if n != 4:
                return result
            if name == 'cross_entropy':
                return value, result[1]
            arrays = result[0] if isinstance(result, tuple) else result
            arrays['W_v1'] = np.where(np.eye(len(arrays['W_v1'])) > 0, value, arrays['W_v1'])
            return result
        return self.wrapped(name, after=after)

    @invariant('train')
    def test_learns_a_repeating_text(self):
        self.set(t, n_iterations=200, eval_interval=100)
        data = np.frombuffer(b'abcdefgh' * 20, np.uint8)
        _, history, best_step, best_loss, _ = self.train(data, data)
        self.assertGreater(history[0, 2], 5)  # Guessing one byte out of 256 costs 5.5.
        self.assertLess(best_loss, history[0, 2] / 3)
        self.assertEqual(best_step, 200)
        with self.subTest(kind='design'):
            self.assertLess(best_loss, 0.1)

    @invariant('train')
    def test_returns_the_best_weights_it_saw(self):
        for losses in itertools.permutations([1.0, 2.0, 3.0]):
            with self.subTest(losses=losses):
                seen = self.script_losses(losses)
                best, history, best_step, best_loss, _ = self.train()
                i = losses.index(1.0)
                self.assertEqual((best_step, best_loss), (5 * i, 1.0))
                self.assertEqual(history[:, 1:].tolist(), [[9.0, loss] for loss in losses])
                for name in best:
                    np.testing.assert_array_equal(best[name], seen[i][name])
                    self.assertFalse(np.array_equal(best[name], seen[i - 1][name]), name)

    @design('train')
    def test_keeps_the_earliest_of_equal_losses(self):
        self.script_losses([2.0, 1.0, 1.0])
        self.assertEqual(self.train()[2], 5)

    @design('train')
    def test_evaluates_at_every_interval_and_at_the_end(self):
        for n, interval, expected in [(10, 5, [0, 5, 10]), (7, 3, [0, 3, 6, 7]), (3, 10, [0, 3])]:
            with self.subTest(n=n, interval=interval):
                self.set(t, n_iterations=n, eval_interval=interval)
                self.assertEqual(self.train()[1][:, 0].tolist(), expected)

    @invariant('train', 'loss_and_gradients')
    def test_threads_train_the_same_way(self):
        """Up to float32 rounding, whether rows split evenly (2 threads) or not (3)."""
        data = self.rng.integers(256, size=500).astype(np.uint8)
        alone = self.train(data, data)
        for threads in (2, 3):
            with self.subTest(threads=threads):
                self.set(t, n_threads=threads)
                shared = self.train(data, data)
                self.assertClose(shared[1], alone[1], 1e-4, 'loss history')
                for name in alone[0]:
                    self.assertClose(shared[0][name], alone[0][name], 1e-3, name)

    @invariant('train')
    def test_same_seed_same_run(self):
        data = self.rng.integers(256, size=500).astype(np.uint8)
        first, again = self.train(data, data), self.train(data, data)
        self.set(t, seed=4)
        other = self.train(data, data)
        np.testing.assert_array_equal(first[1], again[1])
        for name in first[0]:
            np.testing.assert_array_equal(first[0][name], again[0][name])
        self.assertFalse(np.array_equal(first[1], other[1]))

    @invariant('train')
    def test_never_trains_on_validation_text(self):
        """Every batch is a new one from the training text. Every evaluation looks at both
        texts, always at the same windows."""
        evaluated, batches = [], []
        text = self.rng.integers(100, size=400).astype(np.uint8)  # Validation adds 100.

        def evaluate(p, x, y):
            evaluated.append((x, y))
            return 1.0
        self.set(t, evaluate=evaluate)
        with self.wrapped('forward', before=lambda tokens, p: batches.append(tokens)):
            self.train(text, text + np.uint8(100))
        self.assertLess(max(batch.max() for batch in batches), 100)
        self.assertEqual(len({batch.tobytes() for batch in batches}), len(batches))
        windows = {x.tobytes() + y.tobytes(): set((x >= 100).ravel().tolist()) for x, y in evaluated}
        self.assertCountEqual(windows.values(), [{False}, {True}])
        with self.subTest(kind='design'):
            self.assertEqual([batch.shape for batch in batches], [(4, 8)] * 10)
            self.assertEqual([x.shape for x, _ in evaluated], [(6, 8)] * 6)

    @invariant('train')
    def test_stopping_keeps_the_best_weights(self):
        """Ctrl-C at any point after the second evaluation."""
        for name in ('get_batch', 'forward', 'cross_entropy', 'backward', 'adam', 'evaluate'):
            with self.subTest(interrupted=name):
                seen = self.script_losses([2.0, 1.0, 3.0])

                def interrupt(*_):
                    if len(seen) == 2:
                        raise Interrupt
                with self.wrapped(name, before=interrupt):
                    best, history, best_step, best_loss, _ = self.train()
                self.assertEqual((best_step, best_loss), (5, 1.0))
                self.assertEqual(history.tolist(), [[0, 9, 2], [5, 9, 1]])
                np.testing.assert_array_equal(best['W_o1'], seen[1]['W_o1'])

    @known_bug('best_step is not set yet, so train() ends with an UnboundLocalError')
    @invariant('train')
    def test_stopping_during_the_first_evaluation(self):
        """There is nothing to keep yet, so just stop."""
        def interrupted(*_):
            raise Interrupt
        self.set(t, evaluate=interrupted)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.suppress(Interrupt, SystemExit):
            t.train(self.ones, self.twos)

    @invariant('train')
    def test_nonfinite_numbers_end_training(self):
        """Rather than train on, or save, weights that are nan."""
        for name, value in itertools.product(('cross_entropy', 'backward', 'adam'), (np.nan, np.inf, -np.inf)):
            with self.subTest(spoiled=name, value=value):
                self.script_losses([1.0, 1.0, 1.0])
                with self.spoiled(name, value), self.assertRaises(FloatingPointError):
                    self.train()

    @invariant('train')
    def test_needs_one_full_window_of_each_split(self):
        for n_train, n_val in [(8, 100), (100, 8)]:
            with self.subTest(n_train=n_train, n_val=n_val), self.assertRaises(ValueError):
                self.train(self.ones[:n_train], self.twos[:n_val])
        self.train(self.ones[:9], self.twos[:9])

    @design('train')
    def test_messages(self):
        """What it says when it cannot go on."""
        messages = {'short training text': self.message(self.train, self.ones[:8]),
                    'short validation text': self.message(self.train, self.ones, self.twos[:8])}
        for name in ('cross_entropy', 'backward', 'adam'):
            self.script_losses([1.0, 1.0, 1.0])
            with self.spoiled(name, np.nan):
                messages[name] = self.message(self.train)
        self.recorded(messages=messages)

    @design('train')
    def test_printed_table(self):
        self.script_losses([3.0, 1.0, 2.0])
        best, *_, output = self.train()
        self.assertEqual(output.splitlines(), [
            f'Trainable parameters: {sum(w.size for w in best.values())}',
            ' step    train    valid   valid perplexity',
            '    0   9.0000   3.0000     20.09',
            '    5   9.0000   1.0000      2.72',
            '   10   9.0000   2.0000      7.39',
            'Lowest validation loss at step 5: 1.0000'])

    @design('train')
    def test_progress_lines(self):
        """One every progress_seconds, with the mean loss since the one before."""
        self.script_losses([1.0, 1.0, 1.0])
        seconds = itertools.count(100, 2)  # Each look at the clock takes two seconds.
        self.set(t, progress_seconds=4, time=types.SimpleNamespace(monotonic=lambda: next(seconds)),
                 learning_rate_at=lambda step: step / 1000)
        with self.wrapped('cross_entropy', after=lambda n, result: (float(n**2), result[1])):
            lines = [line for line in self.train()[-1].splitlines() if line.startswith('progress')]
        self.assertEqual(lines, ['progress step 2/10  loss 2.5000  lr 2.00e-03  time 6.0',
                                 'progress step 4/10  loss 12.5000  lr 4.00e-03  time 12.0',
                                 'progress step 6/10  loss 30.5000  lr 6.00e-03  time 18.0',
                                 'progress step 8/10  loss 56.5000  lr 8.00e-03  time 24.0',
                                 'progress step 10/10  loss 90.5000  lr 1.00e-02  time 30.0'])

    @design('train')
    def test_recorded_run(self):
        """The losses of a short run from a fixed seed: they move if anything at all does."""
        data = np.frombuffer(b'A short text to learn from, more than once. ' * 9, np.uint8)
        _, history, best_step, _, _ = self.train(data, data[::-1])
        self.recorded(tol=1e-4, history=history.tolist(), best_step=best_step)


class SelfCheck(Case):
    """gradient_check() guards every training run, so it has to notice mistakes."""

    def setUp(self):
        super().setUp()
        self.present = dict(layers=t.layers, n_heads=t.n_heads)
        self.set(t, layers=(('attention', 1), ('mlp', 1)), n_heads=1)

    def run_check(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            t.gradient_check()
        return output.getvalue()

    def spoiled(self, name, factor):
        """While active, backward() returns one derivative times factor."""
        backward = t.backward

        def wrong(*args):
            grads = backward(*args)
            return {**grads, name: grads[name] * factor}
        return mock.patch.object(t, 'backward', wrong)

    @invariant('gradient_check')
    def test_passes(self):
        """With the present model, as before training."""
        self.set(t, **self.present)
        output = self.run_check()
        with self.subTest(kind='design'):
            errors = [float(error) for error in re.findall(r'relative gradient error (\S+)', output)]
            self.assertEqual(len(errors), len(t.initialize_parameters(self.rng, 1, 1, t.n_heads, 1)))
            self.assertLess(max(errors), 1e-7)  # In float32 they would be larger.
            self.assertRegex(output, r'^E {7}relative gradient error \d\.\d{3}e-\d\d\n')
            self.assertTrue(output.endswith('\nCausality check passed\n'))

    @invariant('gradient_check')
    def test_notices_a_wrong_derivative(self):
        """Of any weight, also if only part of it is wrong."""
        for name in t.initialize_parameters(self.rng, 1, 1, 1, 1):
            for factor in (1.0001, 0.9999, -1, 0, np.nan):
                with self.subTest(name=name, factor=factor), self.spoiled(name, factor), \
                        self.assertRaises(ArithmeticError):
                    self.run_check()

    @design('gradient_check')
    def test_limit(self):
        """Relative errors below 1e-5 pass. A factor of 1 + 2e-5 is an error of 1e-5, because
        it is relative to the sum of both sizes."""
        for name in ('E', 'beta2', 'W_out'):
            with self.subTest(name=name):
                with self.spoiled(name, 1 + 1.95e-5):
                    self.run_check()
                with self.spoiled(name, 1 + 2.05e-5), self.assertRaises(ArithmeticError):
                    self.run_check()

    @invariant('gradient_check')
    def test_notices_float64_numbers(self):
        for name in ('forward', 'cross_entropy', 'backward', 'adam'):
            step = getattr(t, name)

            def promote(*args):
                result = step(*args)
                first, *rest = result if isinstance(result, tuple) else [result]
                first = ({key: w.astype(np.float64) for key, w in first.items()} if isinstance(first, dict)
                         else np.float64(first))
                return (first, *rest) if isinstance(result, tuple) else first
            with self.subTest(step=name), mock.patch.object(t, name, promote), self.assertRaises(TypeError):
                self.run_check()

    @invariant('gradient_check')
    def test_notices_a_look_at_the_future(self):
        """Even if only one position sees only one later character, and hardly."""
        forward = t.forward
        for i, j in itertools.combinations(range(4), 2):
            def leaky(tokens, p):
                logits, cache = forward(tokens, p)
                leak = 1e-6 * (np.arange(tokens.shape[1])[:, None] == i) * tokens[:, j][:, None, None]
                return logits + leak.astype(logits.dtype), cache
            with self.subTest(position=i, sees=j), mock.patch.object(t, 'forward', leaky), \
                    self.assertRaises(AssertionError):
                self.run_check()

    @design('gradient_check')
    def test_messages(self):
        with self.spoiled('W_q1', 2):
            wrong = self.message(self.run_check)
        adam = t.adam
        with mock.patch.object(t, 'adam', lambda *args: [{**d, 'more': np.ones(1, np.int32), 'E': np.ones(1)}
                                                         for d in adam(*args)]):
            self.recorded(wrong=wrong, promoted=self.message(self.run_check))


class Program(Case):
    """python transformer.py from start to end, on small copies of the project."""

    settings = dict(n_blocks=1, n_heads=2, context_length=16, embedding_dim=16, hidden_dim=32,
                    batch_size=8, eval_interval=10, eval_windows=8, warmup_steps=5, seed=11,
                    learning_rate=0.01, min_lr_fraction=0.2)

    def saved(self, folder):
        with np.load(folder / 'model.npz') as f:
            return str(f['config']), {name: f[name] for name in f.files if name != 'config'}

    @invariant('__main__')
    def test_trains_and_saves(self):
        """Runs here, with a stand-in for matplotlib that notes what is drawn."""
        folder = scratch_project(self.folder, **self.settings, n_iterations=60)
        (folder / 'training').mkdir()
        # The texts differ in one letter, which shows what the model has learned from.
        (folder / 'training/train.txt').write_text('abcdefgh' * 200)
        (folder / 'training/val.txt').write_text('abcdefgz' * 20)
        self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))
        figure = mock.MagicMock()
        with contextlib.redirect_stdout(io.StringIO()) as printed, \
                mock.patch.dict(sys.modules, {'matplotlib': figure, 'matplotlib.pyplot': figure.pyplot}):
            seen = runpy.run_path(str(folder / 'transformer.py'), run_name='__main__')
        output, history = printed.getvalue(), seen['history']

        with self.subTest('checks its derivatives before it trains'):
            before, _, _ = output.partition('Trainable parameters')
            self.assertIn('Causality check passed', before)
        text, weights = self.saved(folder)
        config = json.loads(text)
        with self.subTest('saves the best weights'):
            self.assertEqual(sorted(weights), sorted(seen['params']))
            for name, w in seen['params'].items():
                np.testing.assert_array_equal(weights[name], w)
            i = history[:, 2].argmin()
            self.assertEqual((config['best_step'], config['val_loss']), (history[i, 0], history[i, 2]))
            self.assertGreater(config['best_step'], 0)
        with self.subTest('learns from the training text only'):
            chances = t.softmax(seen['forward'](np.frombuffer(b'abcdefg', np.uint8)[None], weights)[0])[0, -1]
            self.assertGreater(chances[ord('h')], 10 * chances[ord('z')])
        with self.subTest('draws both losses'):
            curves = {call.kwargs['label'][:5].lower(): call.args for call in figure.pyplot.plot.call_args_list}
            for name, column in [('train', 1), ('valid', 2)]:
                np.testing.assert_array_equal(curves[name], [history[:, 0], history[:, column]])

        with self.subTest(kind='design'):
            expected = dict(
                layers=['attention', 'mlp'], n_heads=2, activation=t.architecture()['activation'], n_blocks=1,
                context_length=16, embedding_dim=16, hidden_dim=32, vocab_size=256,
                dtype=np.dtype(t.dtype).name, batch_size=8, learning_rate=0.01, warmup_steps=5,
                min_lr_fraction=0.2, n_iterations=60, last_eval_step=60, eval_windows=8, seed=11,
                threads=seen['n_threads'], best_step=config['best_step'], val_loss=config['val_loss'],
                data='training/train.txt')
            self.assertEqual(text, json.dumps(expected))
            self.assertEqual(output.splitlines()[-2:], [
                f"Lowest validation loss at step {config['best_step']}: {config['val_loss']:.4f}",
                f"Saved the step {config['best_step']} weights to model.npz"])
        with self.subTest(kind='design'):
            calls = [str(call) for call in figure.mock_calls if '.plot(' not in str(call)]
            self.recorded(figure=calls, curves=[call.kwargs for call in figure.pyplot.plot.call_args_list])

    @invariant('__main__')
    def test_a_stopped_job_saves_its_weights(self):
        """SIGTERM is what qdel and the walltime limit send."""
        self.stop_a_job()

    @invariant('__main__', 'n_threads', 'loss_and_gradients', 'thread_pool')
    def test_a_stopped_job_with_threads_saves_its_weights(self):
        """The signal reaches the main thread while the others are busy with their rows.
        TRAIN_THREADS, which train.sh and train.pbs set, is the number of threads."""
        self.assertEqual(self.stop_a_job(TRAIN_THREADS='3')['threads'], 3)

    def stop_a_job(self, **environment):
        folder = scratch_project(self.folder, **self.settings, n_iterations=1_000_000, text_file='corpus.txt')
        (folder / 'corpus.txt').write_text('The quick brown fox jumps over the lazy dog. ' * 40)
        with subprocess.Popen([sys.executable, '-B', '-u', 'transformer.py'], cwd=folder, text=True,
                              env={**os.environ, **environment},
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
            self.addCleanup(process.kill)
            printed = []
            for line in process.stdout:
                printed.append(line)
                if line.split()[:1] == ['20']:  # The evaluation at step 20.
                    process.send_signal(signal.SIGTERM)
        self.assertEqual(process.returncode, 0, ''.join(printed))
        text, weights = self.saved(folder)
        self.assertGreaterEqual(json.loads(text)['last_eval_step'], 20)
        self.assertTrue(np.isfinite(weights['E']).all())
        self.assertTrue((folder / 'loss.png').read_bytes().startswith(b'\x89PNG'))
        with self.subTest(kind='design'):
            self.assertEqual(json.loads(text)['data'], 'corpus.txt')
        return json.loads(text)
