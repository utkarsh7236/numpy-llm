"""Sampling text: transformer.generate and the generate.py program."""

import contextlib
import io
import itertools
import re
import subprocess
import sys
from unittest import mock

from support import Case, Interrupt, design, dtypes, invariant, precision, scratch_project

import numpy as np
import pyarrow
import pyarrow.parquet

import generate
import prepare_data
import reference
import transformer as t


class Sampling(Case):
    """transformer.generate with a stand-in for the model, except where noted."""

    def model(self, T=4, C=256):
        return {'P': np.zeros((T, 1)), 'W_out': np.zeros((1, C))}

    def script(self, text):
        """Make the model certain of each next byte of text in turn. Returns what it was fed."""
        fed, coming = [], iter(text.encode())

        def forward(tokens, p):
            fed.append(bytes(tokens[0].tolist()).decode(errors='replace'))
            logits = np.zeros((1, tokens.shape[1], 256))
            logits[0, -1, next(coming)] = 1000
            return logits, None
        self.set(t, forward=forward)
        return fed

    @invariant('generate')
    def test_reads_the_latest_context_and_feeds_text_back(self):
        fed = self.script('defgh')
        text = t.generate(self.model(T=4), 'abc', self.rng, n_tokens=5)
        self.assertEqual(text, 'abcdefgh')
        self.assertEqual(fed, ['abc', 'abcd', 'bcde', 'cdef', 'defg'])
        fed = self.script('!')
        t.generate(self.model(T=4), 'a long prompt', self.rng, n_tokens=1)
        self.assertEqual(fed, ['ompt'])

    @design('generate')
    def test_draws_from_the_last_position_at_the_given_temperature(self):
        """Low temperatures sharpen the probabilities and high ones flatten them. Every byte
        has its chance, however unlikely."""
        logits = self.normal(1, 3, 60)
        for temperature, dtype in itertools.product((0.3, 1, 2), dtypes):
            with self.subTest(temperature=temperature, dtype=dtype):
                asked = []

                class Generator:
                    def choice(self, n, p):
                        asked.append((n, p))
                        return 5
                self.set(t, forward=lambda tokens, p: (logits.astype(dtype), None))
                t.generate(self.model(C=60), 'abc', Generator(), 1, temperature)
                [(n, p)] = asked
                self.assertEqual(n, 60)
                self.assertClose(p, reference.softmax((logits[0, -1] / temperature).tolist()),
                                 precision[dtype])

    @invariant('generate')
    def test_letters_come_up_as_often_as_they_should(self):
        for dtype in dtypes:
            with self.subTest(dtype=dtype):
                logits = np.full((1, 1, 256), -np.inf, dtype)
                logits[0, 0, [65, 66, 67]] = np.log([0.6, 0.3, 0.1])
                self.set(t, forward=lambda tokens, p: (logits, None))
                text = t.generate(self.model(), 'x', self.rng, 3000, temperature=1)[1:]
                for letter, share in zip('ABC', (0.6, 0.3, 0.1)):
                    self.assertLess(abs(text.count(letter) / 3000 - share), 0.04)

    @design('generate')
    def test_stops_at_the_stop_text(self):
        for coming, stop, expected in [
                ('ok|END more', '|END', 'ok'),  # The stop text is removed.
                ('ok|EN', '|END', 'ok|EN'),  # Only the whole of it counts.
                ('|ENDx', '|END', ''),
                ('|E|END', '|END', '|E'),
                ('é|END', '|END', 'é'),
                ('ok|END', None, 'ok|END'),
                ('ok|END', '', 'ok|END')]:
            with self.subTest(coming=coming, stop=stop):
                self.script(coming)
                self.assertEqual(t.generate(self.model(), 'a|END', self.rng, len(coming.encode()), stop=stop),
                                 'a|END' + expected)  # The one in the prompt does not count.
        self.script('NDxx')
        self.assertEqual(t.generate(self.model(), 'a|E', self.rng, 4, stop='|END'), 'a|ENDxx')

    @invariant('generate')
    def test_number_of_new_bytes(self):
        for n in (0, 1, 7):
            self.script('x' * n)
            self.assertEqual(t.generate(self.model(), 'ab', self.rng, n), 'ab' + 'x' * n)

    @invariant('generate')
    def test_refuses_what_it_cannot_sample(self):
        self.script('x' * 10)
        for prompt, temperature in [('', 1), ('a', 0), ('a', -1)]:
            with self.subTest(prompt=prompt, temperature=temperature), self.assertRaises(ValueError):
                t.generate(self.model(), prompt, self.rng, 1, temperature)
        with self.subTest(kind='design'):
            self.recorded(messages=[self.message(t.generate, self.model(), prompt, self.rng, 1, temperature)
                                    for prompt, temperature in [('', 1), ('a', 0)]])

    @invariant('generate')
    def test_same_seed_same_text(self):
        """With a real network, well past the length of its context."""
        for dtype in dtypes:
            with self.subTest(dtype=dtype):
                p = self.network(C=256, dtype=dtype)
                first, again, other = (t.generate(p, 'Hé', np.random.default_rng(seed), 40)
                                       for seed in (1, 1, 2))
                self.assertEqual(first, again)
                self.assertNotEqual(first, other)
                self.assertTrue(first.startswith('Hé'))


class Options:
    """Stands in for the parsed command line."""

    def __init__(self, raw=False, tokens=50, temperature=0.5):
        self.raw, self.tokens, self.temperature = raw, tokens, temperature


class Reply(Case):
    def answer(self, text):
        """Make transformer.generate add text to its prompt. Returns the calls it gets."""
        calls = []

        def generate_text(p, prompt, rng, n_tokens=None, temperature=None, stop=None):
            calls.append(dict(prompt=prompt, n_tokens=n_tokens, temperature=temperature, stop=stop))
            return prompt + text
        self.set(t, generate=generate_text)
        return calls

    @design('generate.reply')
    def test_chat_format(self):
        calls = self.answer('\n  An answer. \n')
        self.assertEqual(generate.reply({}, 'A question?', self.rng, Options()), 'An answer.')
        self.assertEqual(calls, [dict(prompt='User: A question?\nAssistant:', n_tokens=50,
                                      temperature=0.5, stop='\nUser:')])

    @design('generate.reply')
    def test_raw_text_is_continued_as_it_is(self):
        calls = self.answer('  and on \n')
        self.assertEqual(generate.reply({}, 'Once', self.rng, Options(raw=True)), '  and on \n')
        self.assertEqual(calls, [dict(prompt='Once', n_tokens=50, temperature=0.5, stop=None)])

    @invariant('generate.reply', 'prepare_data.conversations')
    def test_prompts_look_like_the_training_text(self):
        """The model only knows conversations as prepare_data.py wrote them."""
        turns = [dict(role=role, content=text) for role, text in
                 [('user', 'Hello?'), ('assistant', 'Hi!'), ('user', 'Bye.')]]
        self.set(prepare_data, root=self.folder)
        (self.folder / 'data').mkdir()
        pyarrow.parquet.write_table(pyarrow.table({'messages': [turns]}), 'data/x-0.parquet')
        [written] = prepare_data.conversations('x')
        calls = self.answer(' Hi!')
        generate.reply({}, 'Hello?', self.rng, Options())
        self.assertTrue(written.startswith(calls[0]['prompt'] + ' Hi!' + calls[0]['stop']), written)


class Layout(Case):
    def layout(self, text, columns=40):
        self.environ(COLUMNS=str(columns), LINES='24')
        label, _, body = generate.layout(text).partition('\n')
        self.assertEqual(label, 'Assistant:')
        return body

    @design('generate.layout')
    def test_label_and_empty_reply(self):
        self.assertEqual(generate.layout('Hi.'), 'Assistant:\nHi.')
        self.assertEqual(generate.layout(''), 'Assistant:\n(empty reply)')

    @invariant('generate.layout')
    def test_keeps_every_word_within_the_width(self):
        words = [''.join(self.rng.choice(list('abc-é'), size=n)) for n in self.rng.integers(1, 12, 300)]
        text = ' '.join(words)
        for columns, width, kind in [(12, 12, 'invariant'), (40, 40, 'invariant'), (100, 100, 'design'),
                                     (250, 100, 'design')]:
            with self.subTest(columns=columns, kind=kind):
                lines = self.layout(text, columns).split('\n')
                self.assertEqual(' '.join(lines), text)
                self.assertLessEqual(max(map(len, lines)), width)
                # Each line is as full as it can be.
                for line, following in zip(lines, lines[1:]):
                    self.assertGreater(len(line) + 1 + len(following.split()[0]), width)

    @design('generate.layout')
    def test_keeps_line_breaks_and_indentation(self):
        code = 'def f(x):\n    return x\n\n\tdone  '
        self.assertEqual(self.layout(code), code)
        long = '    - ' + 'word ' * 12
        lines = self.layout('Intro\n' + long).split('\n')
        self.assertEqual(lines[0], 'Intro')
        self.assertGreater(len(lines), 2)
        self.assertTrue(lines[1].startswith('    - word'))
        for line in lines[2:]:
            self.assertTrue(line.startswith('    word'), line)

    @design('generate.layout')
    def test_never_breaks_a_word(self):
        """Such as a link, or one with hyphens."""
        link = 'https://example.org/' + 'a-b' * 20
        self.assertEqual(self.layout(f'See {link} now').split('\n'), ['See', link, 'now'])
        exact = 'x' * 20 + ' ' + 'y' * 19
        self.assertEqual(self.layout(exact), exact)
        self.assertEqual(self.layout(exact + 'y'), exact.replace(' ', '\n') + 'y')


class Chat(Case):
    def chat(self, *typed, raw=False):
        """Type each line in turn. An exception is raised instead of typed. Returns the
        messages that got a reply, the prompts shown and the output."""
        messages, prompts, lines = [], [], iter(typed)

        def read(prompt=''):
            prompts.append(prompt)
            line = next(lines)
            if isinstance(line, type):
                raise line
            return line

        def reply(params, message, rng, args):
            messages.append(message)
            return f'reply to {message}'
        self.set(generate, reply=reply)
        with contextlib.redirect_stdout(io.StringIO()) as output, self.handles_interrupts(), \
                mock.patch('builtins.input', read):
            generate.chat({}, self.rng, Options(raw=raw))
        self.assertEqual(list(lines), [], 'it stopped reading too early')
        return messages, prompts, output.getvalue()

    @invariant('generate.chat')
    def test_answers_until_told_to_stop(self):
        for last, kind in [(EOFError, 'invariant'), (Interrupt, 'invariant'), ('', 'design'), ('   ', 'design'),
                           ('exit', 'design'), ('QUIT', 'design'), ('Exit ', 'design')]:
            with self.subTest(last=last, kind=kind):
                self.assertEqual(self.chat('one', ' two ', last)[0], ['one', 'two'])

    @design('generate.chat')
    def test_look(self):
        _, prompts, output = self.chat('one', '')
        _, raw_prompts, raw_output = self.chat('one', EOFError, raw=True)
        self.recorded(prompts=prompts, output=output, raw_prompts=raw_prompts, raw_output=raw_output)


class Main(Case):
    def setUp(self):
        super().setUp()
        self.loaded, self.replies = [], []
        params = self.network(C=256, T=16)

        def load_model(path):
            self.loaded.append(str(path))
            return params, dict(val_loss=1.2345, best_step=34000)

        def reply(params, message, rng, args):
            self.replies.append((message, rng.integers(1000), args))
            return f'reply to {message}'
        self.set(t, load_model=load_model)
        self.set(generate, reply=reply)

    def main(self, *arguments):
        self.set(sys, argv=['generate.py', *arguments])
        with contextlib.redirect_stdout(io.StringIO()) as output:
            generate.main()
        return output.getvalue()

    @design('generate.main', 'generate.examples')
    def test_messages(self):
        output = self.main('one', 'two')
        header, *rest = output.split('\n\n')
        self.assertRegex(header, r'^Loaded .*model\.npz: \d+ blocks, 2 heads, T=16, d=8, h=6, '
                                 r'4,\d\d\d parameters, validation loss 1\.23[45] at step 34,000$')
        self.assertEqual(rest, [part for message in ('one', 'two') for part in
                                (f'Temperature {t.temperature}\nYou: {message}',
                                 f'Assistant:\nreply to {message}')] + [''])
        self.assertFalse((self.folder / 'results.txt').exists())

    @design('generate.main')
    def test_without_a_message_the_examples_go_to_a_file(self):
        output = self.main()
        self.assertEqual([message for message, *_ in self.replies], generate.examples)
        written = (self.folder / 'results.txt').read_text(encoding='utf-8')
        self.assertIn(written.strip(), output)
        self.assertEqual(written.count('Temperature'), len(generate.examples))
        self.assertTrue(written.endswith(f'reply to {generate.examples[-1]}\n'))

    @design('generate.main')
    def test_options(self):
        self.main('hello')
        _, draw, options = self.replies[-1]
        self.assertEqual((options.temperature, options.tokens, options.raw, options.chat),
                         (t.temperature, 2000, False, False))
        self.assertEqual(self.loaded, [str(t.model_file)])
        self.assertEqual(draw, np.random.default_rng(t.seed + 1).integers(1000))

        output = self.main('hello', '--temperature', '0.25', '--tokens', '9', '--seed', '5', '--raw',
                           '--model', 'other.npz')
        _, draw, options = self.replies[-1]
        self.assertEqual((options.temperature, options.tokens, options.raw), (0.25, 9, True))
        self.assertEqual(self.loaded[-1], 'other.npz')
        self.assertEqual(draw, np.random.default_rng(5).integers(1000))
        self.assertTrue(output.endswith('\n\nTemperature 0.25\nhelloreply to hello\n\n'), output)

    @design('generate.main')
    def test_help(self):
        with self.assertRaises(SystemExit) as caught, contextlib.redirect_stdout(io.StringIO()) as output:
            self.set(sys, argv=['generate.py', '--help'])
            self.environ(COLUMNS='200')
            generate.main()
        self.assertEqual(caught.exception.code, 0)
        help_text = ' '.join(output.getvalue().split())
        self.assertIn(generate.__doc__.split('\n')[0], help_text)
        self.recorded(options=re.findall(r'(--?\w+(?: [A-Z]+)?|messages) +([a-z][a-z ]+[a-z])', help_text))

    @design('generate.main')
    def test_chat_option(self):
        calls = []
        self.set(generate, chat=lambda params, rng, args: calls.append((params, args.chat)))
        self.main('--chat')
        self.assertEqual([(sorted(params), chat) for params, chat in calls],
                         [(sorted(self.network()), True)])
        self.assertEqual(self.replies, [])

    @invariant('generate.main')
    def test_a_missing_or_foreign_model_ends_with_a_message(self):
        for error in (FileNotFoundError, ValueError):
            def load_model(path):
                raise error('Train one first.')
            with self.subTest(error=error), self.assertRaises(SystemExit) as caught:
                self.set(t, load_model=load_model)
                self.main('hello')
            self.assertEqual(str(caught.exception.code), 'Train one first.')

    @invariant('generate.__main__')
    def test_as_a_program(self):
        """python generate.py with a saved model, and without one."""
        folder = scratch_project(self.folder, n_blocks=1, n_heads=2)
        command = [sys.executable, '-B', 'generate.py', 'Hello', '--tokens', '5']
        missing = subprocess.run(command, cwd=folder, capture_output=True, text=True)
        self.assertEqual(missing.returncode, 1)
        self.assertIn('model.npz', missing.stderr)
        self.assertNotIn('Traceback', missing.stderr)
        p = self.network(C=256, T=16, dtype=np.float32)
        t.save_model(folder / 'model.npz', p, dict(t.architecture(), val_loss=1.5, best_step=20))
        done = subprocess.run(command, cwd=folder, capture_output=True, text=True)
        self.assertEqual((done.returncode, done.stderr), (0, ''))
        self.assertIn('Hello', done.stdout)
