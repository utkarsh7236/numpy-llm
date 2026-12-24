"""Combinations of the math operations, including ones the current model does not use.

Each backward function sees only the derivative arriving from above and hands one down, so
a longer chain adds nothing beyond its neighbouring pairs. Chains of up to three steps and
stacks of up to four sublayers therefore stand in for any depth.
"""

import itertools

from support import Case, design, dtypes, grid, invariant

import numpy as np

import reference
import transformer as t

steps = {'LayerNorm': (t.layer_norm, t.layer_norm_backward),
         'attention': (t.attention, t.attention_backward),
         'MLP': (t.mlp, t.mlp_backward)}
stacks = [stack for length in range(5)
          for stack in itertools.product(('attention', 'mlp'), repeat=length)]


class Chains(Case):
    @invariant('layer_norm_backward', 'attention_backward', 'mlp_backward')
    def test_every_order_of_steps(self):
        """All 258 chains of one to three steps out of LayerNorm, attention and MLP, each
        with and without a residual connection around it."""
        p = self.network(('attention', 'mlp') * 3)
        x = self.normal(2, 3, 8)
        kinds = list(itertools.product(steps, (False, True)))

        def run(chain, x, p):
            caches = []
            for n, (kind, residual) in enumerate(chain, 1):
                out, cache = steps[kind][0](x, p, n)
                x = x + out if residual else out
                caches.append(cache)
            return x, caches

        for chain in (c for length in (1, 2, 3) for c in itertools.product(kinds, repeat=length)):
            with self.subTest(chain=' -> '.join('x + ' * residual + kind for kind, residual in chain)):
                out, caches = run(chain, x, p)
                dout, grads = self.normal(*out.shape), {}
                dx = dout
                for n, (kind, residual) in reversed(list(enumerate(chain, 1))):
                    below = steps[kind][1](dx, caches[n - 1], p, n, grads)
                    dx = dx + below if residual else below
                self.assertGradient(dx, lambda x: (dout * run(chain, x, p)[0]).sum(), x,
                                    'input derivative', every=False)
                for name in grads:
                    self.assertGradient(
                        grads[name], lambda w: (dout * run(chain, x, {**p, name: w})[0]).sum(),
                        p[name], f'{name} derivative', every=False)


class Networks(Case):
    """Whole networks: all 31 stacks of up to four attention and MLP sublayers, and more."""

    @design('forward')
    def test_scores_match_the_formulas(self):
        for case in grid(stack=stacks, heads=(1, 2, 4)):
            with self.subTest(**case):
                p, tokens = self.network(**case), self.tokens(2, 3)
                expected = [reference.forward(row, p, t.layers, case['heads'], 1e-5)
                            for row in tokens.tolist()]
                self.assertClose(t.forward(tokens, p)[0], expected, 1e-11)

    @invariant('backward')
    def test_derivatives(self):
        for case in grid(stack=stacks, heads=(1, 2, 4)):
            with self.subTest(**case):
                p, tokens, y = self.network(**case), self.tokens(2, 3), self.tokens(2, 3)
                logits, cache = t.forward(tokens, p)
                grads = t.backward(t.cross_entropy(logits, y)[1], cache, p)
                self.assertEqual(sorted(grads), sorted(p))
                for name in p:
                    self.assertGradient(
                        grads[name],
                        lambda w: t.cross_entropy(t.forward(tokens, {**p, name: w})[0], y)[0],
                        p[name], f'{name} derivative', every=False)

    @invariant('forward')
    def test_no_prediction_depends_on_the_future(self):
        """The scores for the first characters are the same whatever follows, if anything."""
        for case in grid(stack=stacks, heads=(1, 2, 4)):
            with self.subTest(**case):
                p, tokens = self.network(**case), self.tokens(2, 4)
                logits, _ = t.forward(tokens, p)
                for T in (1, 2, 3):
                    others = np.where(np.arange(4) >= T, (tokens + 1) % 5, tokens)
                    self.assertClose(t.forward(others, p)[0][:, :T], logits[:, :T])
                    self.assertClose(t.forward(tokens[:, :T], p)[0], logits[:, :T])

    @invariant('adam', 'backward')
    def test_a_training_step_lowers_the_loss(self):
        """The whole cycle: scores, loss, derivatives, update."""
        self.set(t, learning_rate=1e-4, warmup_steps=1, n_iterations=10)
        for case in grid(stack=stacks, heads=(1, 2, 4), dtype=dtypes):
            with self.subTest(**case):
                p, tokens, y = self.network(**case), self.tokens(4, 4), self.tokens(4, 4)
                logits, cache = t.forward(tokens, p)
                before, dlogits = t.cross_entropy(logits, y)
                zeros = {name: np.zeros_like(w) for name, w in p.items()}
                p, _, _ = t.adam(p, t.backward(dlogits, cache, p), zeros, zeros, 1)
                self.assertLess(t.cross_entropy(t.forward(tokens, p)[0], y)[0], before)

    @invariant('forward', 'backward')
    def test_every_size(self):
        """All shapes of batch, window, context, width, hidden layer and vocabulary fit."""
        for case in grid(B=(1, 2), T=(1, 3), longer=(0, 2), H=(1, 2), width=(1, 3), h=(1, 5),
                         C=(2, 7), dtype=dtypes):
            with self.subTest(**case):
                p = self.network(heads=case['H'], C=case['C'], T=case['T'] + case['longer'],
                                 d=case['H'] * case['width'], h=case['h'], dtype=case['dtype'])
                tokens, y = (self.tokens(case['B'], case['T'], C=case['C']) for _ in range(2))
                logits, cache = t.forward(tokens, p)
                loss, dlogits = t.cross_entropy(logits, y)
                grads = t.backward(dlogits, cache, p)
                for name, w in p.items():
                    self.assertEqual((grads[name].shape, grads[name].dtype), (w.shape, w.dtype))
                    self.assertTrue(np.isfinite(grads[name]).all())
                self.assertTrue(np.isfinite(loss))
