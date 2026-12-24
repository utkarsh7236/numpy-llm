"""Every hand-written derivative against the slope of the function it belongs to.

These checks are exact to about 1e-10, unlike gradient_check() in transformer.py, which allows
1e-5 and runs at the initial gains and shifts (1 and 0), where some mistakes do not show.
"""

from support import Case, design, grid, invariant

import numpy as np

import transformer as t


class Derivatives(Case):
    @invariant('gelu_derivative', 'gelu')
    def test_gelu(self):
        r = np.linspace(-6, 6, 50)  # Not 0, where an activation may have a corner.
        z, s = t.gelu(r)
        self.assertGradient(t.gelu_derivative(r, s, z), lambda r: t.gelu(r)[0].sum(), r)

    @invariant('cross_entropy')
    def test_cross_entropy(self):
        for case in grid(B=(1, 2), T=(1, 3), C=(2, 5)):
            with self.subTest(**case):
                logits = self.normal(case['B'], case['T'], case['C'])
                y = self.tokens(case['B'], case['T'], C=case['C'])
                self.assertGradient(t.cross_entropy(logits, y)[1],
                                    lambda x: t.cross_entropy(x, y)[0], logits)

    def check(self, step, step_backward, p, n, x):
        """Check a sublayer's derivatives with respect to its input and to each of its weights.

        The scalar is sum(dout * output) for a random dout, so every element of the output
        counts, each with its own factor.
        """
        out, cache = step(x, p, n)
        dout, grads = self.normal(*out.shape), {}
        dx = step_backward(dout, cache, p, n, grads)
        self.assertGradient(dx, lambda x: (dout * step(x, p, n)[0]).sum(), x, 'input derivative')
        for name in grads:
            self.assertGradient(grads[name], lambda w: (dout * step(x, {**p, name: w}, n)[0]).sum(),
                                p[name], f'{name} derivative')
        used = {name for name, w in p.items() if (step(x, {**p, name: w + 1}, n)[0] != out).any()}
        self.assertEqual(used - grads.keys(), set(), 'weights without a derivative')

    @invariant('layer_norm_backward', 'layer_norm')
    def test_layer_norm(self):
        for case in grid(B=(1, 2), T=(1, 3), d=(2, 5), scale=(0.01, 1, 100)):
            with self.subTest(**case):
                p = self.network(('mlp',), d=case['d'], heads=1)
                x = self.normal(case['B'], case['T'], case['d'], scale=case['scale'])
                self.check(t.layer_norm, t.layer_norm_backward, p, 2, x)

    @invariant('mlp_backward', 'mlp')
    def test_mlp(self):
        for case in grid(B=(1, 2), T=(1, 3)):
            with self.subTest(**case):
                p = self.network(('mlp', 'mlp'), d=3, heads=1, h=4)
                x = self.normal(case['B'], case['T'], 3)
                self.check(t.mlp, t.mlp_backward, p, 2, x)

    @invariant('attention_backward', 'attention')
    def test_attention(self):
        for case in grid(H=(1, 2, 4), B=(1, 2), T=(1, 2, 4)):
            with self.subTest(**case):
                p = self.network(('attention', 'attention'), heads=case['H'], d=4)
                x = self.normal(case['B'], case['T'], 4)
                self.check(t.attention, t.attention_backward, p, 2, x)

    @invariant('backward', 'forward', 'sublayer_backwards')
    def test_every_weight_of_a_whole_network(self):
        p = self.network(('attention', 'mlp'), C=4, T=4, d=4, h=3)
        # Three of the four positions, a repeated token and one that does not occur.
        tokens, y = np.array([[0, 1, 0], [2, 1, 1]]), self.tokens(2, 3, C=4)
        logits, cache = t.forward(tokens, p)
        grads = t.backward(t.cross_entropy(logits, y)[1], cache, p)
        self.assertEqual(sorted(grads), sorted(p))
        for name in p:
            with self.subTest(weight=name):
                self.assertGradient(
                    grads[name],
                    lambda w: t.cross_entropy(t.forward(tokens, {**p, name: w})[0], y)[0], p[name])

    @design('backward')
    def test_batch_derivative_is_the_mean_over_sequences(self):
        p = self.network()
        tokens, y = self.tokens(3, 4), self.tokens(3, 4)

        def gradient(rows):
            logits, cache = t.forward(tokens[rows], p)
            return t.backward(t.cross_entropy(logits, y[rows])[1], cache, p)
        whole, parts = gradient(slice(None)), [gradient(slice(b, b + 1)) for b in range(3)]
        for name in p:
            with self.subTest(weight=name):
                self.assertClose(whole[name], sum(part[name] for part in parts) / 3)
