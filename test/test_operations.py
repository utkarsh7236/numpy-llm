"""Every step of the forward pass: its formula, and the laws it has to obey."""

import math

from support import Case, design, dtypes, freeze, grid, invariant, precision

import numpy as np

import reference
import transformer as t


class Softmax(Case):
    @invariant('softmax')
    def test_formula(self):
        """exp(x) / sum exp(x) over the last axis, for arrays of any rank."""
        for case in grid(shape=[(1,), (4,), (3, 5), (2, 3, 4), (2, 2, 3, 3)], dtype=dtypes):
            with self.subTest(**case):
                x = self.normal(*case['shape'], dtype=case['dtype'])
                rows = [reference.softmax(row) for row in x.reshape(-1, x.shape[-1]).tolist()]
                self.assertClose(t.softmax(x), np.reshape(rows, x.shape), precision[case['dtype']])

    @invariant('softmax')
    def test_extreme_scores(self):
        """No overflow for huge scores, and a masked score (-inf) gets exactly no weight."""
        inf = np.inf
        for dtype in dtypes:
            for scores, expected in [([1e4, 0, -1e4], [1, 0, 0]), ([-1e4, -1e4], [.5, .5]),
                                     ([-inf, 3, -inf, 3], [0, .5, 0, .5]), ([0, -inf], [1, 0])]:
                with self.subTest(dtype=dtype, scores=scores):
                    np.testing.assert_array_equal(t.softmax(np.array(scores, dtype)), expected)

    @invariant('softmax')
    def test_a_common_shift_changes_nothing(self):
        x = self.normal(3, 5)
        for shift in (-700, 1, 700):
            with self.subTest(shift=shift):
                self.assertClose(t.softmax(x + shift), t.softmax(x))


class LayerNorm(Case):
    @design('layer_norm', 'norm_eps')
    def test_formula(self):
        for case in grid(B=(1, 2), T=(1, 3), d=(1, 2, 7), scale=(1e-3, 1, 1e3), dtype=dtypes):
            with self.subTest(**case):
                dtype, d = case['dtype'], case['d']
                y = self.normal(case['B'], case['T'], d, dtype=dtype, scale=case['scale']) + dtype(2)
                p = {'gamma3': self.normal(d, dtype=dtype), 'beta3': self.normal(d, dtype=dtype)}
                expected = [reference.layer_norm(rows, p['gamma3'].tolist(), p['beta3'].tolist(), 1e-5)
                            for rows in y.tolist()]
                # Subtracting the mean from nearly equal float32 numbers loses digits.
                tol = precision[dtype] * (100 if case['scale'] < 1 else 1)
                self.assertClose(t.layer_norm(y, p, 3)[0], expected, tol)

    @design('layer_norm')
    def test_rows_get_zero_mean_and_unit_variance(self):
        p = {'gamma1': np.ones(50), 'beta1': np.zeros(50)}
        out, _ = t.layer_norm(5 + 3 * self.normal(2, 4, 50), p, 1)
        self.assertClose(out.mean(axis=-1), np.zeros((2, 4)))
        self.assertClose(out.var(axis=-1), np.ones((2, 4)), 1e-5)

    @invariant('layer_norm')
    def test_equal_numbers_do_not_divide_by_zero(self):
        p = {'gamma1': self.normal(4), 'beta1': self.normal(4)}
        for value in (0.0, 7.0, 1e8):
            with self.subTest(value=value):
                self.assertTrue(np.isfinite(t.layer_norm(np.full((1, 2, 4), value), p, 1)[0]).all())


class Heads(Case):
    @invariant('split_heads', 'merge_heads')
    def test_merging_undoes_splitting(self):
        for case in grid(H=(1, 2, 3, 6), B=(1, 2), T=(1, 5)):
            with self.subTest(**case):
                self.set(t, n_heads=case['H'])
                x = self.normal(case['B'], case['T'], 6)
                heads = t.split_heads(x)
                np.testing.assert_array_equal(t.merge_heads(heads), x)
                np.testing.assert_array_equal(t.split_heads(t.merge_heads(heads)), heads)

    @design('split_heads')
    def test_each_head_takes_its_own_block_of_columns(self):
        for H in (1, 2, 3, 6):
            with self.subTest(H=H):
                self.set(t, n_heads=H)
                x = self.normal(2, 5, 6)
                heads = t.split_heads(x)
                self.assertEqual(heads.shape, (2, H, 5, 6 // H))
                for a in range(H):
                    np.testing.assert_array_equal(heads[:, a], x[:, :, a * 6 // H:(a + 1) * 6 // H])


class Attention(Case):
    @design('attention')
    def test_formula(self):
        for case in grid(H=(1, 2, 4), B=(1, 2), T=(1, 2, 5), dtype=dtypes):
            with self.subTest(**case):
                p = self.network(('attention',), heads=case['H'], dtype=case['dtype'])
                x = self.normal(case['B'], case['T'], 8, dtype=case['dtype'])
                weights = [p[f'W_{name}1'].tolist() for name in 'qkvo']
                expected = [reference.attention(rows, *weights, case['H']) for rows in x.tolist()]
                self.assertClose(t.attention(x, p, 1)[0], expected, precision[case['dtype']])

    @invariant('attention')
    def test_no_position_sees_a_later_one(self):
        """Changing row t leaves the rows before it exactly as they were, and changes row t."""
        for case in grid(H=(1, 2, 4), t=(0, 1, 2, 3, 4)):
            with self.subTest(**case):
                p = self.network(('attention',), heads=case['H'])
                x = self.normal(2, 5, 8)
                changed = x.copy()
                changed[:, case['t']] += 1000 * self.normal(2, 8)
                same = (t.attention(x, p, 1)[0] == t.attention(changed, p, 1)[0]).all(axis=(0, 2))
                self.assertEqual(same.tolist()[:case['t'] + 1], [True] * case['t'] + [False])

    @invariant('attention')
    def test_weights_sum_to_one(self):
        """The average of equal rows is that row, however many there are."""
        for H in (1, 2, 4):
            with self.subTest(H=H):
                p = self.network(('attention',), heads=H)
                row = self.normal(8)
                out = t.attention(np.tile(row, (1, 6, 1)), p, 1)[0]
                self.assertClose(out[0], np.tile(row @ p['W_v1'] @ p['W_o1'], (6, 1)))


class Mlp(Case):
    @design('gelu', 'gelu_scale')
    def test_gelu_formula(self):
        r = np.linspace(-8, 8, 321)
        for dtype in dtypes:
            with self.subTest(dtype=dtype):
                self.assertClose(t.gelu(r.astype(dtype))[0], [reference.gelu(x) for x in r],
                                 precision[dtype])

    @design('gelu')
    def test_gelu_is_close_to_its_exact_form(self):
        """r times the probability that a standard normal number is below r."""
        r = np.linspace(-6, 6, 1201)
        exact = [x * (1 + math.erf(x / math.sqrt(2))) / 2 for x in r]
        self.assertLess(np.abs(t.gelu(r)[0] - exact).max(), 5e-4)

    @design('mlp')
    def test_formula(self):
        for case in grid(B=(1, 2), T=(1, 3), dtype=dtypes):
            with self.subTest(**case):
                p = self.network(('mlp',), dtype=case['dtype'])
                x = self.normal(case['B'], case['T'], 8, dtype=case['dtype'])
                expected = [reference.mlp(rows, p['W_up1'].tolist(), p['W_down1'].tolist())
                            for rows in x.tolist()]
                self.assertClose(t.mlp(x, p, 1)[0], expected, precision[case['dtype']])


class Independence(Case):
    @invariant('layer_norm', 'mlp')
    def test_rows_do_not_mix(self):
        """LayerNorm and the MLP treat every position of every sequence on its own."""
        p = self.network()
        x = self.normal(2, 3, 8)
        for name, step in [('layer_norm', t.layer_norm), ('mlp', t.mlp)]:
            whole = step(x, p, 1)[0]
            for b, i in np.ndindex(2, 3):
                with self.subTest(covers=name, b=b, i=i):
                    self.assertClose(step(x[b:b+1, i:i+1], p, 1)[0], whole[b:b+1, i:i+1])

    @invariant('attention', 'forward')
    def test_sequences_do_not_mix(self):
        p = self.network()
        x, tokens = self.normal(3, 4, 8), self.tokens(3, 4)
        for name, step, batch in [('attention', lambda x: t.attention(x, p, 1)[0], x),
                                  ('forward', lambda x: t.forward(x, p)[0], tokens)]:
            for b in range(3):
                with self.subTest(covers=name, b=b):
                    self.assertClose(step(batch[b:b+1]), step(batch)[b:b+1])


class Forward(Case):
    @design('forward', 'layers', 'sublayers')
    def test_formula(self):
        """The model as it is set up now: its own stack of sublayers and number of heads."""
        stack = [kind for kind, _ in t.layers]
        p = self.network(stack, heads=t.n_heads, d=2 * t.n_heads)
        tokens = self.tokens(2, 3)
        expected = [reference.forward(row, p, t.layers, t.n_heads, 1e-5) for row in tokens.tolist()]
        self.assertClose(t.forward(tokens, p)[0], expected, 1e-11)

    @invariant('forward')
    def test_scores_have_one_row_per_position(self):
        for case in grid(B=(1, 3), T=(1, 2, 4), C=(1, 5)):
            with self.subTest(**case):
                p = self.network(C=case['C'])
                logits, _ = t.forward(self.tokens(case['B'], case['T'], C=case['C']), p)
                self.assertEqual(logits.shape, (case['B'], case['T'], case['C']))


class CrossEntropy(Case):
    @design('cross_entropy')
    def test_formula(self):
        for case in grid(B=(1, 2), T=(1, 3), C=(2, 5), dtype=dtypes):
            with self.subTest(**case):
                shape = case['B'], case['T'], case['C']
                logits = self.normal(*shape, dtype=case['dtype'], scale=3)
                y = self.tokens(*shape[:2], C=case['C'])
                loss, _ = t.cross_entropy(logits, y)
                self.assertClose(loss, reference.loss(logits.tolist(), y.tolist()),
                                 precision[case['dtype']])

    @invariant('cross_entropy')
    def test_equal_scores_cost_the_log_of_the_vocabulary(self):
        for C in (2, 256):
            with self.subTest(C=C):
                loss, _ = t.cross_entropy(np.full((2, 3, C), 7.0), self.tokens(2, 3, C=C))
                self.assertClose(loss, math.log(C))

    @design('cross_entropy')
    def test_no_log_of_zero(self):
        """A confident wrong answer costs the difference in scores, even if exp() underflows."""
        for dtype in dtypes:
            for right, expected in [(0, 0), (1, 5000)]:
                with self.subTest(dtype=dtype, right=right):
                    loss, dlogits = t.cross_entropy(np.array([[[5000, 0]]], dtype), np.array([[right]]))
                    self.assertClose(loss, expected, 1e-6)
                    np.testing.assert_array_equal(dlogits, [[[right, -right]]])


class Helpers(Case):
    @invariant('one_hot')
    def test_one_hot(self):
        for shape in [(), (4,), (2, 3), (2, 1, 3)]:
            with self.subTest(shape=shape):
                indices = np.asarray(self.tokens(*shape))
                np.testing.assert_array_equal(t.one_hot(indices, 5, np.float32), np.eye(5)[indices])

    @invariant('outer_sum')
    def test_outer_sum(self):
        for shape in [(1,), (3,), (2, 3)]:
            with self.subTest(shape=shape):
                left, right = self.normal(*shape, 4), self.normal(*shape, 5)
                expected = sum(np.outer(left[i], right[i]) for i in np.ndindex(shape))
                self.assertClose(t.outer_sum(left, right), expected)


class EveryStep(Case):
    """Rules for the numerics of every step, forward and backward."""

    def steps(self, dtype, scale=1.0):
        """Yield (name, function, inputs) for each step of the model and of its training."""
        p = self.network(('attention', 'mlp'), dtype=dtype)
        x, dout = (self.normal(2, 3, 8, dtype=dtype, scale=scale) for _ in range(2))
        logits = self.normal(2, 3, 5, dtype=dtype, scale=scale)
        tokens, y = self.tokens(2, 3), self.tokens(2, 3)
        z, s = t.gelu(x)
        _, norm_cache = t.layer_norm(x, p, 1)
        _, attention_cache = t.attention(x, p, 1)
        _, mlp_cache = t.mlp(x, p, 1)
        scores, cache = t.forward(tokens, p)
        moments = {name: abs(self.normal(*w.shape, dtype=dtype)) for name, w in p.items()}

        def backward_with_weights(step):
            def run(*args):
                grads = {}
                return step(*args, grads), grads
            return run

        yield 'softmax', t.softmax, (x,)
        yield 'one_hot', t.one_hot, (tokens, 5, dtype)
        yield 'outer_sum', t.outer_sum, (x, logits)
        yield 'split_heads', t.split_heads, (x,)
        yield 'merge_heads', t.merge_heads, (t.split_heads(x),)
        yield 'gelu', t.gelu, (x,)
        yield 'gelu_derivative', t.gelu_derivative, (x, s, z)
        yield 'layer_norm', t.layer_norm, (x, p, 1)
        yield 'attention', t.attention, (x, p, 1)
        yield 'mlp', t.mlp, (x, p, 1)
        yield 'forward', t.forward, (tokens, p)
        yield 'cross_entropy', t.cross_entropy, (logits, y)
        yield 'layer_norm_backward', backward_with_weights(t.layer_norm_backward), (dout, norm_cache, p, 1)
        yield 'attention_backward', backward_with_weights(t.attention_backward), (dout, attention_cache, p, 1)
        yield 'mlp_backward', backward_with_weights(t.mlp_backward), (dout, mlp_cache, p, 1)
        yield 'backward', t.backward, (t.cross_entropy(scores, y)[1], cache, p)
        yield 'adam', t.adam, (p, moments, moments, moments, 3)

    def arrays(self, item):
        """The floating-point arrays and numbers in nested results. Whole numbers are tokens."""
        if isinstance(item, dict):
            item = list(item.values())
        if isinstance(item, (tuple, list)):
            return [a for part in item for a in self.arrays(part)]
        return [] if np.asarray(item).dtype.kind in 'iu' else [np.asarray(item)]

    @invariant()
    def test_keeps_the_dtype(self):
        """float32 in, float32 out: one stray float64 number would slow down all of training."""
        for dtype in dtypes:
            for name, step, inputs in self.steps(dtype):
                with self.subTest(covers=name, dtype=dtype):
                    self.assertEqual({a.dtype.name for a in self.arrays(step(*inputs))},
                                     {np.dtype(dtype).name})

    @invariant()
    def test_leaves_its_inputs_alone(self):
        """Later steps reuse them, and JAX arrays cannot be written to at all."""
        for name, step, inputs in self.steps(np.float64):
            with self.subTest(covers=name):
                step(*freeze(inputs))

    @invariant()
    def test_float32_agrees_with_float64(self):
        for name, step, inputs in self.steps(np.float32):
            with self.subTest(covers=name):
                double = step(*self.convert(inputs, np.float64))
                for a, b in zip(self.arrays(step(*inputs)), self.arrays(double), strict=True):
                    self.assertClose(a, b, 1e-4)

    @invariant()
    def test_stays_finite(self):
        """Neither tiny nor large numbers give nan or inf."""
        for dtype, scale in [(d, s) for d in dtypes for s in (0, 1e-6, 1e3, 1e6)]:
            for name, step, inputs in self.steps(dtype, scale):
                with self.subTest(covers=name, dtype=dtype, scale=scale):
                    for a in self.arrays(step(*inputs)):
                        self.assertTrue(np.isfinite(a).all(), 'nan or inf')

    def convert(self, item, dtype):
        if isinstance(item, dict):
            return {key: self.convert(value, dtype) for key, value in item.items()}
        if isinstance(item, (tuple, list)):
            return tuple(self.convert(part, dtype) for part in item)
        if isinstance(item, np.ndarray) and item.dtype.kind == 'f':
            return item.astype(dtype)
        return dtype if isinstance(item, type) else item  # one_hot takes the dtype itself.
