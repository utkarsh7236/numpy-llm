"""Text to bytes, training windows, and prepare_data.py. Nothing here goes online or touches
the real training folder."""

import contextlib
import hashlib
import io
import json
import runpy
import shutil
import sys
import types
import urllib.error
from pathlib import Path
from unittest import mock

from support import Case, design, invariant, scratch_project

import numpy as np
import pyarrow
import pyarrow.parquet

import prepare_data
import transformer as t


class Bytes(Case):
    texts = ['', 'plain text\n', 'naïve “quotes” – é', '文字', '🚀', '\0\t\x7f',
             ''.join(map(chr, [*range(0x800), 0x7ff, 0x800, 0xffff, 0x10000, 0x10ffff]))]

    @invariant('encode', 'decode')
    def test_round_trip(self):
        for text in self.texts:
            with self.subTest(text=text[:20]):
                self.assertEqual(t.decode(t.encode(text)), text)
                self.assertEqual(t.decode(t.encode(text).tolist()), text)

    @design('encode')
    def test_tokens_are_utf8_bytes(self):
        for text in self.texts:
            with self.subTest(text=text[:20]):
                tokens = t.encode(text)
                self.assertEqual(tokens.dtype, np.int32)
                self.assertEqual(tokens.tolist(), list(text.encode('utf-8')))

    @invariant('decode')
    def test_any_bytes_can_be_shown(self):
        """The model can stop in the middle of a character or write an impossible one."""
        self.assertEqual(t.decode([72, 105, 0xc3]), 'Hi\ufffd')
        self.assertEqual(t.decode([0xff, 65]), '\ufffdA')
        self.assertEqual(len(t.decode(range(256))[:128]), 128)


class Splits(Case):
    def load(self):
        folder = self.folder / 'elsewhere'
        folder.mkdir()
        self.set(t, data_dir=folder, text_file=None)
        (folder / 'train.txt').write_bytes(b'training')
        (folder / 'val.txt').write_bytes(b'validation')
        return t.load_splits()

    @invariant('load_splits')
    def test_reads_both_files(self):
        train, val = self.load()
        self.assertEqual((bytes(train), bytes(val)), (b'training', b'validation'))
        self.assertEqual((train.dtype, val.dtype), (np.uint8, np.uint8))

    @design('load_splits')
    def test_only_the_training_bytes_are_in_memory(self):
        """Many small reads from a memory map are too slow on Lustre."""
        train, val = self.load()
        self.assertNotIsInstance(train, np.memmap)
        self.assertIsInstance(val, np.memmap)
        self.assertFalse(val.flags.writeable)

    @design('load_splits')
    def test_one_file_is_split_90_to_10(self):
        for n in (10, 11, 19, 1000):
            with self.subTest(n=n):
                text = bytes(i % 251 for i in range(n))
                Path('all.txt').write_bytes(text)
                self.set(t, text_file='all.txt')
                train, val = t.load_splits()
                self.assertEqual(bytes(train) + bytes(val), text)
                self.assertEqual(len(train), n * 9 // 10)

    @design('load_splits')
    def test_missing_data(self):
        self.set(t, data_dir=self.folder, text_file=None)
        self.recorded(message=self.message(t.load_splits))


class Batches(Case):
    def setUp(self):
        super().setUp()
        self.set(t, context_length=5, batch_size=3)

    @invariant('get_batch')
    def test_targets_are_the_next_bytes(self):
        data = np.arange(100, 200, dtype=np.uint8)
        for size, rows in [(None, 3), (1, 1), (40, 40)]:
            with self.subTest(size=size):
                x, y = t.get_batch(data, self.rng, size)
                self.assertEqual((x.shape, y.shape), ((rows, 5), (rows, 5)))
                self.assertEqual((x.dtype, y.dtype), (np.int32, np.int32))
                np.testing.assert_array_equal(x, x[:, :1] + np.arange(5))  # Consecutive.
                np.testing.assert_array_equal(y, x + 1)

    @invariant('get_batch')
    def test_every_window_is_equally_likely(self):
        """From the very first to the very last one, and never past the end."""
        for n in (6, 7, 12):
            with self.subTest(n=n):
                x, _ = t.get_batch(np.arange(n, dtype=np.uint8), self.rng, 6000)
                starts, counts = np.unique(x[:, 0], return_counts=True)
                self.assertEqual(starts.tolist(), list(range(n - 5)))
                self.assertLess(np.abs(counts * (n - 5) / 6000 - 1).max(), 0.2)

    @invariant('get_batch')
    def test_reads_a_memory_map(self):
        Path('data.txt').write_bytes(bytes(range(50)))
        data = np.memmap('data.txt', dtype=np.uint8, mode='r')
        a, b = (t.get_batch(data, np.random.default_rng(2)) for _ in range(2))
        np.testing.assert_array_equal(a, b)
        x, _ = t.get_batch(data.__array__(), np.random.default_rng(2))
        np.testing.assert_array_equal(a[0], x)


class Web:
    """Stands in for the Hugging Face hub: serves files and notes what was asked for."""

    size = None  # What it says about the size of every file, if not the truth.

    def __init__(self, files, tree):
        self.files, self.tree, self.fetched = files, tree, []

    def urlopen(self, url):
        if url != self.tree:
            raise urllib.error.URLError(f'unexpected address {url}')
        listing = [dict(path=path, size=self.size or len(data), lfs=dict(oid=hashlib.sha256(data).hexdigest()))
                   for path, data in self.files.items()]
        return contextlib.closing(io.BytesIO(json.dumps(listing).encode()))

    def urlretrieve(self, url, target):
        self.fetched.append(url)
        Path(target).write_bytes(self.sent(url.split('/resolve/rev/')[1]))

    def sent(self, path):
        return self.files[path]


class Download(Case):
    files = {'data/a.parquet': b'first', 'data/b.parquet': b'second', 'data/notes.md': b'no'}
    tree = 'https://huggingface.co/api/datasets/me/set/tree/rev/data'

    def setUp(self):
        super().setUp()
        self.set(prepare_data, root=self.folder / 'training')
        self.web = Web(self.files, self.tree)

    def download(self, folder='data'):
        with mock.patch.multiple('urllib.request', urlopen=self.web.urlopen,
                                 urlretrieve=self.web.urlretrieve), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            prepare_data.download('me/set', 'rev', folder, lambda path: path.endswith('.parquet'), 'here')
        return output.getvalue()

    def found(self):
        return {path.name: path.read_bytes() for path in (self.folder / 'training/here').iterdir()}

    @invariant('prepare_data.download', 'prepare_data.sha256')
    def test_fetches_the_chosen_files_once(self):
        self.download()
        self.assertEqual(self.found(), {'a.parquet': b'first', 'b.parquet': b'second'})
        self.assertEqual(self.web.fetched, [f'https://huggingface.co/datasets/me/set/resolve/rev/{path}'
                                            for path in ('data/a.parquet', 'data/b.parquet')])
        self.download()
        self.assertEqual(len(self.web.fetched), 2)

    @invariant('prepare_data.download')
    def test_replaces_damaged_files(self):
        for damage in (b'fir', b'fxrst'):  # Another size, and the same size.
            with self.subTest(damage=damage):
                self.download()
                (self.folder / 'training/here/a.parquet').write_bytes(damage)
                self.web.fetched.clear()
                self.download()
                self.assertEqual(self.found()['a.parquet'], b'first')
                self.assertEqual(len(self.web.fetched), 1)

    @invariant('prepare_data.download')
    def test_a_bad_download_is_not_used(self):
        self.web.sent = lambda path: b'garbage'
        with self.assertRaises(OSError):
            self.download()
        self.assertNotIn('a.parquet', self.found())

    @design('prepare_data.download')
    def test_messages(self):
        """What it says about each file, and about a damaged one. The sizes are made up."""
        self.web.size = 123_456_789
        said = self.download()
        self.web.sent = lambda path: b'garbage'
        (self.folder / 'training/here/a.parquet').unlink()
        self.recorded(said=said, damaged=self.message(self.download))

    @invariant('prepare_data.download')
    def test_files_at_the_top_of_a_repository(self):
        self.web = Web({'c.parquet': b'third'}, 'https://huggingface.co/api/datasets/me/set/tree/rev')
        self.download(folder='')
        self.assertEqual(self.found(), {'c.parquet': b'third'})

    @invariant('prepare_data.sha256')
    def test_checksum(self):
        for size in (0, 1, 1 << 24, (1 << 24) + 1):  # It reads 2**24 bytes at a time.
            with self.subTest(size=size):
                data = b'x' * size
                Path('file').write_bytes(data)
                self.assertEqual(prepare_data.sha256('file'), hashlib.sha256(data).hexdigest())


def write_conversations(folder, name, conversations):
    """Write a parquet file of conversations, each a list of (role, text) turns."""
    folder.mkdir(parents=True, exist_ok=True)
    messages = [[dict(role=role, content=text) for role, text in turns] for turns in conversations]
    pyarrow.parquet.write_table(pyarrow.table({'messages': messages, 'other': [0] * len(messages)}),
                                folder / name)


class Flatten(Case):
    def setUp(self):
        super().setUp()
        self.set(prepare_data, root=self.folder)

    @design('prepare_data.conversations')
    def test_conversations(self):
        """One line per turn that says something, from every file of the split, in order."""
        write_conversations(self.folder / 'data', '1k-1-of-2.parquet', [[('user', 'third'), ('assistant', 'yes')]])
        write_conversations(self.folder / 'data', '1k-0-of-2.parquet', [
            [('system', ' \n'), ('user', 'Hi\nthere '), ('assistant', 'Hello!')], [('SYSTEM', 'Be brief.')]])
        write_conversations(self.folder / 'data', '11k-0-of-1.parquet', [[('user', 'another split')]])
        self.assertEqual(list(prepare_data.conversations('1k')),
                         ['User: Hi\nthere \nAssistant: Hello!', 'System: Be brief.',
                          'User: third\nAssistant: yes'])
        self.recorded(message=self.message(next, prepare_data.conversations('2k')))

    @invariant('prepare_data.conversations')
    def test_no_conversation_is_lost_between_batches(self):
        turns = [[('user', str(i))] for i in range(10_001)]  # It reads 10,000 at a time.
        write_conversations(self.folder / 'data', 'big-0.parquet', turns)
        numbers = [text.split()[-1] for text in prepare_data.conversations('big')]
        self.assertTrue(numbers == [str(i) for i in range(10_001)], f'{len(numbers)} conversations')

    @design('prepare_data.documents')
    def test_documents(self):
        """Only a line that is exactly --- separates two documents."""
        for text, expected in [
                ('one\n---\ntwo\nlines\n---\n', ['one', 'two\nlines']),
                ('---\n\n  one  \n\n---\n---\n \n---\ntwo', ['one', 'two']),
                ('a\n----\nb\n ---\nc\n--- \nd\n---x', ['a\n----\nb\n ---\nc\n--- \nd\n---x']),
                ('a\r\n---\r\nb', ['a', 'b']),
                ('', []), ('---', [])]:
            with self.subTest(text=text):
                Path('text.txt').write_bytes(text.encode())
                self.assertEqual(list(prepare_data.documents('text.txt')), expected)
        Path('text.txt').write_bytes(b'caf\xe9')
        self.assertEqual(list(prepare_data.documents('text.txt')), ['caf\ufffd'])

    def write_sources(self, n=1500):
        write_conversations(self.folder / 'data', 'x-0.parquet',
                            [[('user', f'chat {i}')] for i in range(n)])
        (self.folder / 'space').mkdir()
        self.set(prepare_data, space_files=['one.txt', 'two.txt'])
        for name in ('one', 'two'):
            text = '---\n'.join(f'{name} {i} “é”\n' for i in range(n))
            (self.folder / f'space/{name}.txt').write_text(text, encoding='utf-8')

    def flatten(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            prepare_data.flatten('x')
        return [(self.folder / f'{name}.txt').read_text(encoding='utf-8') for name in ('train', 'val')], \
            output.getvalue()

    @invariant('prepare_data.flatten')
    def test_every_text_lands_in_one_split(self):
        """In its original order, followed by a blank line. Shared text would flatter the
        validation loss."""
        self.write_sources()
        (train, val), _ = self.flatten()
        everything = ([f'User: chat {i}' for i in range(1500)]
                      + [f'{name} {i} “é”' for name in ('one', 'two') for i in range(1500)])
        parts = []
        for text in (train, val):
            self.assertTrue(text.endswith('\n\n'))
            parts.append(text[:-2].split('\n\n'))
        order = {text: i for i, text in enumerate(everything)}
        self.assertEqual(sorted(parts[0] + parts[1], key=order.get), everything)
        for part in parts:
            self.assertEqual(part, sorted(part, key=order.get))

    @design('prepare_data.flatten', 'prepare_data.val_fraction')
    def test_a_tenth_of_each_source_is_held_out(self):
        self.write_sources()
        (_, val), output = self.flatten()
        for name in ('User: chat', 'one', 'two'):
            with self.subTest(source=name):
                self.assertTrue(100 < val.count(name) < 200, val.count(name))
        self.recorded(output=output, held_out=val.split('\n\n')[:5])

    @design('prepare_data.flatten')
    def test_reported_numbers(self):
        """The number of texts of each source and the size of each file."""
        self.write_sources(3000)
        self.set(prepare_data, val_fraction=0.6)
        sizes, stat = {'train.txt': 7.434e9, 'val.txt': 0.826e9}, Path.stat

        def made_up(path, **options):
            return types.SimpleNamespace(st_size=sizes[path.name]) if path.name in sizes else stat(path, **options)
        with mock.patch.object(Path, 'stat', made_up):
            (train, val), output = self.flatten()
        for i, name in enumerate(('User: chat', 'one', 'two')):
            counts = [sum(text.startswith(f'{name} ') for text in part.split('\n\n')) for part in (train, val)]
            self.assertIn(f': {counts[0]:,} train, {counts[1]:,} val', output.splitlines()[i])
        self.assertEqual(output.splitlines()[3:], ['train.txt: 7.43 GB', 'val.txt: 0.83 GB'])

    @invariant('prepare_data.flatten')
    def test_closes_its_files(self):
        """Before it reports their size, and also after an error halfway."""
        opened = []

        def note(*args, **kwargs):
            opened.append(open(*args, **kwargs))
            return opened[-1]

        def interrupted(split):
            yield 'one \ud800'  # Not valid in UTF-8, so it is replaced.
            raise MemoryError
        self.write_sources(10)
        self.set(prepare_data, conversations=interrupted)
        with mock.patch.object(prepare_data, 'open', note, create=True), self.assertRaises(MemoryError):
            self.flatten()
        self.assertEqual([file.closed for file in opened], [True, True])
        self.assertEqual({Path(file.name).read_text(encoding='utf-8') for file in opened}, {'', 'one ?\n\n'})

    @invariant('prepare_data.flatten')
    def test_same_split_every_time(self):
        self.write_sources(100)
        self.assertEqual(self.flatten(), self.flatten())

    @invariant('prepare_data.__main__')
    def test_as_a_program(self):
        """python prepare_data.py fetches the files it needs of both datasets, then flattens
        the split it is given."""
        folder = scratch_project(self.folder)
        data = folder / 'training/data'
        for split in ('1m', '50k'):
            write_conversations(data, f'{split}-0.parquet', [[('user', split)]] * 20)
        chats = {f'data/{path.name}': path.read_bytes() for path in data.iterdir()} | {'data/notes.md': b'no'}
        shutil.rmtree(folder / 'training')
        texts = {name: b'star\n---\n' * 20 for name in prepare_data.space_files} | {'other.txt': b'no'}
        web = {source['repo']: Web(files, None) for source, files in
               [(prepare_data.chat, chats), (prepare_data.space, texts)]}

        def urlopen(url):
            [(repo, site)] = [(repo, site) for repo, site in web.items() if f'/{repo}/' in url]
            site.tree = url
            return site.urlopen(url)

        def urlretrieve(url, target):
            [site] = [site for repo, site in web.items() if f'/{repo}/' in url]
            path = url.split('/resolve/')[1].split('/', 1)[1]  # After the revision.
            site.fetched.append(path)
            Path(target).write_bytes(site.files[path])
        for arguments, split in [([], '1m'), (['50k'], '50k')]:
            with self.subTest(arguments=arguments), \
                    mock.patch.multiple('urllib.request', urlopen=urlopen, urlretrieve=urlretrieve), \
                    mock.patch.object(sys, 'argv', ['prepare_data.py', *arguments]), \
                    contextlib.redirect_stdout(io.StringIO()):
                runpy.run_path(str(folder / 'prepare_data.py'), run_name='__main__')
                fetched = [sorted(site.fetched) for site in web.values()]
                self.assertEqual(fetched, [sorted(chats.keys() - {'data/notes.md'}), sorted(prepare_data.space_files)])
                text = (folder / 'training/train.txt').read_text() + (folder / 'training/val.txt').read_text()
                self.assertEqual(text.count(f' {split}\n\n'), 20)
                self.assertEqual(text.count('star\n\n'), 60)
