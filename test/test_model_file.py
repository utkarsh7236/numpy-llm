"""The initial weights, and saving and loading a trained model."""

import itertools
import math

from support import Case, design, dtypes, grid, invariant

import numpy as np

import transformer as t


class InitialWeights(Case):
    def draw(self, C, T, d, h, dtype=np.float64, seed=0):
        return t.initialize_parameters(np.random.default_rng(seed), C, T, d, h, dtype)

    @design('initialize_parameters', 'layers')
    def test_names_and_shapes(self):
        for case in grid(sizes=[(5, 3, 8, 6), (2, 1, 4, 1)], stack=[('attention', 'mlp') * 2, ('mlp',), ()]):
            with self.subTest(**case):
                C, T, d, h = case['sizes']
                self.network(case['stack'])  # Sets the stack.
                expected = {'E': (C, d), 'P': (T, d), 'W_out': (d, C)}
                for n in range(1, len(case['stack']) + 2):
                    expected |= {f'gamma{n}': (d,), f'beta{n}': (d,)}
                for i in range(1, case['stack'].count('attention') + 1):
                    expected |= {f'W_{name}{i}': (d, d) for name in 'qkvo'}
                for i in range(1, case['stack'].count('mlp') + 1):
                    expected |= {f'W_up{i}': (d, h), f'W_down{i}': (h, d)}
                self.assertEqual({name: w.shape for name, w in self.draw(C, T, d, h).items()}, expected)

    @design('initialize_parameters')
    def test_spread(self):
        """Normal numbers with standard deviation 1/sqrt(rows), 0.2 in E and 0.02 in P."""
        self.network(('attention', 'mlp'), heads=4)
        p = self.draw(C=300, T=200, d=100, h=400)
        spread = {'E': 0.2, 'P': 0.02, 'W_down1': 1 / math.sqrt(400)}
        for name, w in p.items():
            with self.subTest(weight=name):
                if name.startswith(('gamma', 'beta')):
                    np.testing.assert_array_equal(w, float(name.startswith('gamma')))
                    continue
                w = w / spread.get(name, 1 / math.sqrt(100))
                error = 1 / math.sqrt(w.size)  # Of the mean and, within a factor 2, of the rest.
                self.assertLess(abs(w.mean()), 5 * error)
                self.assertLess(abs(w.std() - 1), 5 * error)
                self.assertLess(abs((np.abs(w) < 1).mean() - 0.6827), 5 * error)

    @invariant('initialize_parameters')
    def test_every_array_has_its_own_numbers(self):
        self.network(('attention', 'mlp') * 2)
        p = self.draw(8, 8, 8, 8)
        matrices = {name: w for name, w in p.items() if w.ndim == 2 and w.any()}
        for a, b in itertools.combinations(matrices, 2):
            self.assertLess(abs(np.corrcoef(p[a].ravel(), p[b].ravel())[0, 1]), 0.6, f'{a} and {b}')

    @invariant('initialize_parameters')
    def test_same_seed_same_weights(self):
        self.network()
        first, again, other = (self.draw(5, 4, 8, 6, seed=seed) for seed in (0, 0, 1))
        for name in first:
            np.testing.assert_array_equal(first[name], again[name])
        self.assertFalse(np.array_equal(first['E'], other['E']))

    @invariant('initialize_parameters')
    def test_dtype(self):
        """Any precision gets the same draws. The settings decide which one is the default."""
        self.network()
        double = self.draw(5, 4, 8, 6)
        for dtype in dtypes:
            for name, w in self.draw(5, 4, 8, 6, dtype).items():
                self.assertEqual(w.dtype, dtype)
                np.testing.assert_array_equal(w, double[name].astype(dtype))
        default = t.initialize_parameters(np.random.default_rng(0), 5, 4, 8, 6)
        self.assertEqual({w.dtype for w in default.values()}, {np.dtype(t.dtype)})

    @invariant('initialize_parameters')
    def test_heads_must_divide_the_width(self):
        for heads, d in itertools.product((1, 2, 3, 4), (4, 6, 9)):
            with self.subTest(heads=heads, d=d):
                self.set(t, n_heads=heads)
                if d % heads:
                    self.assertRaises(ValueError, self.draw, 5, 4, d, 6)
                else:
                    self.draw(5, 4, d, 6)

    @design('initialize_parameters', 'seed')
    def test_recorded_numbers(self):
        """The first number of each array that training starts from, and the size of the model."""
        p = t.initialize_parameters(np.random.default_rng(t.seed), t.vocab_size, t.context_length,
                                    t.embedding_dim, t.hidden_dim)
        self.recorded(tol=1e-6, first={name: float(w.flat[0]) for name, w in p.items()},
                      parameters=sum(w.size for w in p.values()))


class ModelFile(Case):
    info = {'val_loss': 1.25, 'best_step': 500, 'note': 'naïve “text” 文'}

    def save(self, p, **changes):
        """Write model.npz for the present stack, with changes to its record (None: left out)."""
        info = {**t.architecture(), **self.info, **changes}
        t.save_model('model.npz', p, {name: value for name, value in info.items() if value is not None})
        return self.folder / 'model.npz'

    @invariant('save_model', 'load_model')
    def test_round_trip(self):
        for dtype in dtypes:
            with self.subTest(dtype=dtype):
                p = self.network(dtype=dtype)
                loaded, info = t.load_model(self.save(p))
                self.assertEqual(info, {**t.architecture(), **self.info})
                self.assertEqual(sorted(loaded), sorted(p))
                for name in p:
                    self.assertEqual(loaded[name].dtype, dtype)
                    np.testing.assert_array_equal(loaded[name], p[name])

    @invariant('load_model', 'forward')
    def test_sizes_come_from_the_file(self):
        """Changing the hyperparameters does not break a model that is already trained."""
        p, tokens = self.network(C=5, T=4, d=8, h=6), self.tokens(2, 4)
        path = self.save(p)
        self.set(t, context_length=99, embedding_dim=98, hidden_dim=97, vocab_size=96)
        loaded, _ = t.load_model(path)
        np.testing.assert_array_equal(t.forward(tokens, loaded)[0], t.forward(tokens, p)[0])

    @invariant('load_model', 'architecture')
    def test_refuses_another_architecture(self):
        """Weights that fit in shape but mean something else would sample nonsense."""
        p = self.network(('attention', 'mlp'))
        changes = [{key: value} for key in t.architecture() for value in (None, 'another')]
        for change in changes + [dict(layers=['mlp', 'attention']), dict(layers=['attention'])]:
            with self.subTest(**change), self.assertRaises(ValueError):
                t.load_model(self.save(p, **change))
        path = self.save(p)
        t.load_model(path)
        self.network(('attention', 'mlp', 'mlp'))
        with self.subTest('the code changed instead'), self.assertRaises(ValueError):
            t.load_model(path)

    @invariant('load_model')
    def test_refuses_a_file_without_all_weights(self):
        p = self.network()
        for name in p:
            with self.subTest(missing=name), self.assertRaises(ValueError):
                t.load_model(self.save({key: w for key, w in p.items() if key != name}))

    @design('load_model', 'initialize_parameters')
    def test_messages(self):
        """What it says when it cannot go on."""
        path = self.save(self.network(), n_heads=7)
        self.recorded(missing=self.message(t.load_model, 'nothing.npz'),
                      another=self.message(t.load_model, path),
                      width=self.message(t.initialize_parameters, self.rng, 5, 4, 7, 6))

    @design('architecture')
    def test_record_of_the_architecture(self):
        self.recorded(architecture=t.architecture())
