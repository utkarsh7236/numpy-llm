"""train_display.py: what it shows of a training run, here or as a PBS job."""

import contextlib
import io
import itertools
import os
import re
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

from support import Case, Interrupt, design, invariant, known_bug, root, scratch_project

import numpy as np

import train_display as display
import transformer

training_output = '''\
E       relative gradient error 1.661e-09
W_q1    relative gradient error 2.000e-08
Causality check passed
Trainable parameters: 3346944
 step    train    valid   valid perplexity
    0   5.6000   5.5000    244.69
progress step 100/1000  loss 3.2100  lr 1.50e-03  time 50.0
progress step 500/1000  loss 2.5000  lr 3.00e-03  time 250.0
  500   2.4000   2.3000      9.97
progress step 600/1000  loss 2.4500  lr 2.00e-03  time 300.0
 1000   2.2000   2.4000     11.02
Lowest validation loss at step 500: 2.3000
Saved the step 500 weights to model.npz
'''


class Terminal(io.StringIO):
    def isatty(self):
        return True


def screen(text):
    """The lines on a terminal after it received text, without colours."""
    lines, row, column = [''], 0, 0
    for part in re.findall(r'\033\[[\d;]*[A-Za-z]|[\r\n]|[^\033\r\n]+', text):
        if part == '\r':
            column = 0
        elif part == '\n':
            row, column = row + 1, 0
            lines += [''] * (row + 1 - len(lines))
        elif part == '\033[A':
            row -= 1
        elif part == '\033[J':
            lines[row:] = [lines[row][:column]]
        elif not part.startswith('\033'):
            lines[row] = lines[row][:column].ljust(column) + part + lines[row][column + len(part):]
            column += len(part)
        elif not part.endswith('m'):
            raise ValueError(f'unexpected control code {part!r}')
    return lines


class DisplayCase(Case):
    def setUp(self):
        super().setUp()
        self.environ(COLUMNS='100', LINES='24', NO_COLOR=None)

    def show(self, terminal=True):
        """A Display whose output is collected in self.output."""
        self.output = Terminal() if terminal else io.StringIO()
        self.set(sys, stdout=self.output)
        return display.Display('A title')

    def lines(self):
        return screen(self.output.getvalue())


class Clock(Case):
    @design('train_display.clock')
    def test_format(self):
        for seconds, text in [(0, '0:00'), (59.9, '0:59'), (60, '1:00'), (605, '10:05'), (3599, '59:59'),
                              (3600, '1:00:00'), (3661, '1:01:01'), (36_000, '10:00:00')]:
            with self.subTest(seconds=seconds):
                self.assertEqual(display.clock(seconds), text)


class Look(DisplayCase):
    """On a terminal: permanent lines above one footer that is redrawn in place."""

    @invariant(*(f'train_display.Display.{name}' for name in
                 ('__init__', 'start', 'emit', 'tick', 'draw', 'clear_footer', 'finish')))
    def test_footer_stays_below_the_text(self):
        """However many rows it had before, nothing of the old one is left."""
        d = self.show()
        text, rows = ['A title'], ['row 0']
        d.footer = lambda: [[(row, '')] for row in rows]
        d.start()
        d.start()
        self.assertEqual(self.lines(), text + rows)
        for line, n in [('one', 1), ('two', 3), ('three', 2), ('four', 1)]:
            with self.subTest(line=line, rows=n):
                d.emit((line, ''))
                text.append(line)
                self.assertEqual(self.lines(), text + rows)
                rows[:] = [f'row {i}' for i in range(n)]
                d.tick()
                self.assertEqual(self.lines(), text + rows)
        d.finish()
        self.assertEqual(self.lines(), text + [''])
        d.finish(('done', ''))
        self.assertEqual(self.lines(), text + ['done', ''])

    @design('train_display.Display.feed', 'train_display.Display.footer',
            'train_display.Display.eval_row')
    def test_recorded_screens(self):
        """The whole screen halfway through training, at its end and after the last line."""
        d = self.show()
        d.start()
        for line in training_output.splitlines(keepends=True):
            d.feed(line)
            if line.startswith('progress step 500'):
                halfway = self.lines()
        end = self.lines()
        d.finish(('done', ''))
        self.recorded(halfway=halfway, end=end, finished=self.lines())

    @invariant('train_display.Display.feed', 'train_display.Display.eval_row')
    def test_shows_every_evaluation_once(self):
        d = self.show()
        d.start()
        for i, line in enumerate(training_output.splitlines()):
            d.feed(line)
            for _ in range(i % 3):
                d.tick()
        self.assertEqual(d.evals, [(0, 5.6, 5.5), (500, 2.4, 2.3), (1000, 2.2, 2.4)])
        self.assertEqual(d.best, (500, 2.3))
        shown = self.lines()[:-d.footer_height]
        self.assertEqual(shown.count('A title'), 1)
        numbers = [line.replace(',', '').split() for line in shown]
        rows = [words for words in numbers if words[:1] in (['0'], ['500'], ['1000'])]
        self.assertEqual([[float(word) for word in words[:3]] for words in rows], [list(e) for e in d.evals])

    @invariant('train_display.Display.line')
    def test_lines_fit_the_terminal(self):
        """A longer one would wrap, and the footer could no longer be redrawn in place."""
        for columns in (10, 50, 200):
            with self.subTest(columns=columns):
                self.environ(COLUMNS=str(columns))
                d = self.show()
                d.start()
                for line in training_output.splitlines() + ['x' * 300]:
                    d.feed(line)
                    self.assertLess(max(map(len, self.lines())), columns)

    @design('train_display.Display.line', 'train_display.Display.style')
    def test_colours(self):
        parts = [('ab', '1'), ('cd', ''), ('ef', '32;1')]
        self.environ(COLUMNS='6')
        self.assertEqual(self.show().line(parts), '\033[1mab\033[0mcd\033[32;1me\033[0m')
        self.assertEqual(self.show(terminal=False).line(parts), 'abcde')
        self.environ(NO_COLOR='')
        self.assertEqual(self.show().line(parts), 'abcde')

    @invariant('train_display.Display.feed')
    def test_without_a_terminal_the_text_passes_through(self):
        """Except for the progress lines, which are only there for the footer."""
        d = self.show(terminal=False)
        d.start()
        for line in training_output.splitlines(keepends=True):
            d.feed(line)
            d.tick()
        d.finish(('done', ''))
        self.assertEqual(self.output.getvalue(),
                         ''.join(line for line in training_output.splitlines(keepends=True)
                                 if not line.startswith('progress')))

    @design('train_display.Display.feed')
    def test_phases(self):
        d = self.show()
        self.assertEqual(d.phase, 'starting')
        for line, phase in [
                ('job 7.bob2 on tpb204, 8 threads, start 2026-12-23T22:16:01-05:00', 'checking derivatives'),
                ('W_q1    relative gradient error 1.0e-09', 'checking derivatives (W_q1)'),
                ('Causality check passed', 'opening the training data'),
                ('Trainable parameters: 5', 'evaluating step 0'),
                ('    0   5.6000   5.5000    244.69', 'training'),
                ('Stopped early; keeping the best parameters so far.', 'saving the best weights'),
                ('progress step 9/10  loss 1.0  lr 1e-3  time 5.0', 'training'),
                ('   10   5.6000   5.5000    244.69', 'saving the best weights'),
                ('progress step 9/10  loss 1.0  lr 1e-3  time 5.0', 'training'),
                ('Lowest validation loss at step 0: 5.5000', 'saving the best weights'),
                ('Saved the step 0 weights to model.npz', 'writing loss.png')]:
            with self.subTest(line=line):
                d.feed(line)
                self.assertEqual(d.phase, phase)
        shown = '\n'.join(self.lines())
        self.assertIn(' running on tpb204 with 8 threads, started 2026-12-23 22:16:01', shown)
        self.assertIn('stopped early: keeping the best weights so far', shown)
        self.assertTrue(d.stopped_early)

    @invariant('train_display.Display.feed', 'train_display.Display.is_number')
    def test_unknown_text_is_shown_as_it_is(self):
        """Above all a traceback."""
        d = self.show()
        lines = ['Traceback (most recent call last):', '  File "transformer.py", line 1', '   12  not  a  row',
                 'ValueError: 1 2 3 4', '']
        for line in lines:
            d.feed(line + '\n')
        self.assertEqual(self.lines()[:len(lines)], lines)
        self.assertEqual(d.evals, [])

    @design('train_display.Display.eval_row')
    def test_change_and_star(self):
        d = self.show()
        for step, valid in [(0, 3.0), (5, 2.0), (10, 2.5), (15, 1.5)]:
            d.eval_row(step, 9.0, valid, 7.0)
        rows = [line.split() for line in self.lines()[:4]]
        self.assertEqual([row[4:] for row in rows],
                         [['★', 'best'], ['-1.0000', '★', 'best'], ['+0.5000'], ['-1.0000', '★', 'best']])
        self.assertIn('\033[32m  -1.0000', self.output.getvalue())  # Green is better, red is worse.
        self.assertIn('\033[31m  +0.5000', self.output.getvalue())


class Footer(DisplayCase):
    def footer(self, **state):
        """The plain text of each footer row for a Display in the given state."""
        d = self.show()
        for name, value in state.items():
            setattr(d, name, value)
        return [''.join(text for text, _ in row) for row in d.footer()]

    running = dict(phase='training', step=250, total=1000, loss=2.5, lr=0.003, elapsed=100.0)

    @design('train_display.Display.footer')
    def test_progress(self):
        bar, numbers = self.footer(**self.running)
        self.assertEqual(bar, ' ' + '━' * 10 + '─' * 30 + '  25.0%  step 250 of 1,000')
        self.assertEqual(numbers, ' loss 2.5000  lr 3.00e-03  0.40 s/step  elapsed 1:40  left ~5:00')
        self.assertEqual(self.footer(**{**self.running, 'step': 0, 'elapsed': 0.0})[1].split()[-1], '~0:00')
        self.environ(COLUMNS='60')
        self.assertEqual(self.footer(**self.running)[0].count('━'), 5)
        self.environ(COLUMNS='20')
        self.assertEqual(len(re.findall('[━─]', self.footer(**self.running)[0])), 10)

    @design('train_display.Display.footer', 'train_display.Display.tick')
    def test_phase_and_status(self):
        self.assertEqual(self.footer(phase='starting'), [' ⠋ starting'])
        self.assertEqual(self.footer(phase='starting', ticks=12), [' ⠹ starting'])
        self.assertEqual(self.footer(**self.running, status=[('queued', '1'), (' for 1:00', '')]),
                         [' ⠋ queued for 1:00'])
        self.assertEqual(self.footer(**{**self.running, 'phase': 'saving'})[1].split('  ')[0],
                         ' ⠋ saving loss 2.5000')
        d = self.show()
        d.tick()
        d.tick()
        self.assertEqual(self.lines(), [' ⠹ starting'])

    @design('train_display.Display.footer')
    def test_sparkline(self):
        evals = [(0, 9.0, 4.0), (5, 9.0, 2.5), (10, 9.0, 1.0)]
        [row] = self.footer(evals=evals, best=(10, 1.0), phase='training')
        self.assertRegex(row, r'^ valid [▇█]▄▁  best 1\.0000 at step 10 \(perplexity 2\.72\)$')
        [row] = self.footer(evals=[(i, 9.0, 1.0 + i) for i in range(200)], best=(0, 1.0), phase='training')
        self.assertEqual(len(re.findall('[▁-█]', row)), 40)  # The latest that fit.
        self.assertTrue(row.startswith(' valid ▁'))
        [row] = self.footer(evals=[(0, 9.0, 1.0)], best=(0, 1.0), phase='training')
        self.assertTrue(row.startswith(' valid ▁  '))
        self.environ(COLUMNS='20')
        [row] = self.footer(evals=evals * 5, best=(10, 1.0), phase='training')
        self.assertEqual(len(re.findall('[▁-█]', row)), 8)

    @known_bug('the 1e-12 in the sparkline rounds the largest value down to the second-tallest bar')
    @design('train_display.Display.footer')
    def test_largest_value_gets_the_tallest_bar(self):
        [row] = self.footer(evals=[(0, 9.0, 5.5), (5, 9.0, 1.4)], best=(5, 1.4), phase='training')
        self.assertIn('█▁', row)


class Agreement(DisplayCase):
    def feed(self, text):
        """Show text. What the display does not recognise, it shows as it came."""
        d = self.show()
        for line in text.splitlines():
            d.feed(line)
        self.assertEqual(set(text.splitlines()) & set(self.lines()) - {''}, set())
        return d

    @invariant('train_display.Display.feed', 'transformer.train')
    def test_it_understands_a_stopped_training(self):
        self.set(transformer, layers=(('mlp', 1),), n_heads=1, context_length=4, embedding_dim=4, hidden_dim=4,
                 eval_windows=2, eval_interval=1, batch_size=1, progress_seconds=0)
        count, forward = itertools.count(), transformer.forward

        def interrupted(tokens, p):
            if next(count) == 5:  # Two evaluations take four calls.
                raise Interrupt
            return forward(tokens, p)
        self.set(transformer, forward=interrupted)
        with contextlib.redirect_stdout(io.StringIO()) as printed, self.handles_interrupts():
            transformer.train(np.ones(50, np.uint8), np.ones(50, np.uint8))
        d = self.feed(printed.getvalue())
        self.assertTrue(d.stopped_early)
        self.assertEqual([step for step, *_ in d.evals], [0, 1])

    @invariant('train_display.grad_line', 'train_display.progress_line', 'train_display.eval_line',
               'train_display.Display.feed', 'transformer.train', 'transformer.gradient_check')
    def test_it_understands_everything_that_training_prints(self):
        """Run a small training and feed its real output to the display."""
        self.environ(TRAIN_PROGRESS='1e-9')
        folder = scratch_project(self.folder, n_blocks=1, n_heads=2, context_length=8, embedding_dim=8,
                                 hidden_dim=8, eval_windows=4, eval_interval=10, n_iterations=20,
                                 batch_size=2, warmup_steps=5, text_file='corpus.txt')
        (folder / 'corpus.txt').write_text('Some text. ' * 50)
        run = subprocess.run([sys.executable, '-B', 'transformer.py'], cwd=folder, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(run.returncode, 0, run.stdout)
        d = self.feed(run.stdout)
        self.assertEqual([step for step, *_ in d.evals], [0, 10, 20])
        self.assertEqual((d.step, d.total), (20, 20))
        self.assertEqual(len(d.grad_errors), run.stdout.count('relative gradient error'))


class Lines(Case):
    @invariant('train_display.Lines.push', 'train_display.Lines.rest', 'train_display.Lines.__init__')
    def test_any_way_of_cutting_the_bytes_gives_the_same_lines(self):
        data = 'step é\n\nloss 🚀 1\nrest ü'.encode()
        for i in range(len(data) + 1):
            for j in range(i, len(data) + 1):
                lines = display.Lines()
                found = lines.push(data[:i]) + lines.push(data[i:j]) + lines.push(data[j:])
                self.assertEqual(found, ['step é', '', 'loss 🚀 1'])
                self.assertEqual(lines.rest(), ['rest ü'])
                self.assertEqual(lines.rest(), [])


class Run(DisplayCase):
    """run() with a stand-in for transformer.py."""

    def setUp(self):
        super().setUp()
        self.set(display, here=self.folder)
        self.addCleanup(signal.signal, signal.SIGINT, signal.getsignal(signal.SIGINT))

    def run_program(self, program, terminal=True):
        Path('transformer.py').write_text(program)
        self.show(terminal)
        with self.handles_interrupts():
            return display.run()

    @invariant('train_display.run')
    def test_shows_the_output_and_returns_the_status(self):
        Path('output.txt').write_text(training_output + 'no newline at the end')
        program = 'import sys\nsys.stdout.write(open("output.txt").read())\nsys.stdout.flush()\nsys.exit({})'
        for status in (0, 3):
            with self.subTest(status=status):
                self.assertEqual(self.run_program(program.format(status), terminal=False), status)
                self.assertEqual(self.output.getvalue(), re.sub('progress.*\n', '', training_output)
                                 + 'no newline at the end\n')
        self.assertEqual(self.run_program('raise ValueError("broken")', terminal=False), 1)
        self.assertIn('ValueError: broken', self.output.getvalue())

    @design('train_display.run')
    def test_last_line(self):
        for program, expected in [
                ('print("progress step 5/9  loss 1.0  lr 1e-3  time 65.0")',
                 ' ✓ training finished in 1:05; wrote model.npz and loss.png'),
                ('print("Stopped early")', ' ✓ training stopped early; wrote model.npz and loss.png'),
                ('raise SystemExit(3)', ' ✗ training exited with status 3')]:
            with self.subTest(program=program):
                self.run_program(program)
                lines = self.lines()
                self.assertRegex(lines[0], r'^numpy-llm · training on \S+ \(Ctrl-C stops early')
                self.assertEqual(lines[-2:], [expected, ''])

    @invariant('train_display.run', 'train_display.progress_seconds')
    def test_asks_for_progress_lines_only_on_a_terminal(self):
        program = 'import os\nprint("asked for", os.environ.get("TRAIN_PROGRESS"))'
        self.run_program(program)
        self.assertIn(f'asked for {display.progress_seconds}', self.lines())
        self.run_program(program, terminal=False)
        self.assertEqual(self.output.getvalue(), 'asked for None\n')

    @invariant('train_display.run')
    def test_ctrl_c_waits_for_the_weights_to_be_saved(self):
        """The display gets the signal as well, and must outlive the training."""
        status = self.run_program('import os, signal, time\n'
                                  'os.kill(os.getppid(), signal.SIGINT)\n'
                                  'time.sleep(0.4)\n'
                                  'print("Stopped early", flush=True)\n'
                                  'print("Saved the step 5 weights to model.npz")')
        self.assertEqual(status, 0)
        with self.subTest(kind='design'):
            self.assertIn('stopping: saving the best weights', self.output.getvalue())
            self.assertIn(' ✓ saved the step 5 weights to model.npz', self.lines())


class Jobs(DisplayCase):
    """PBS jobs, with stand-ins for its commands."""

    def command(self, name, script):
        """Put a shell script called name first on the PATH."""
        folder = self.folder / 'bin'
        folder.mkdir(exist_ok=True)
        (folder / name).write_text(f'#!/bin/sh\n{script}\n')
        (folder / name).chmod(0o755)
        self.environ(PATH=f'{folder}:{os.environ["PATH"]}')

    @invariant('train_display.qstat')
    def test_reads_the_fields_of_a_job(self):
        self.command('qstat', r'''[ "$*" = "-x -f 7.bob2" ] || exit 1
printf 'Job Id: 7.bob2\n    Job_Name = numpy-llm\n    job_state = Q\n'
printf '    comment = Not Running: would\n\texceed the limit = 5\n    queue = jupiterq\n\n' ''')
        self.assertEqual(display.qstat('7.bob2'), {
            'Job_Name': 'numpy-llm', 'job_state': 'Q', 'queue': 'jupiterq',
            'comment': 'Not Running: wouldexceed the limit = 5'})
        self.command('qstat', 'echo "qstat: Unknown Job Id" >&2; exit 153')
        self.assertEqual(display.qstat('8'), {})

    @invariant('train_display.newest_job', 'train.pbs')
    def test_finds_the_newest_job_or_log(self):
        """Among the user's queued and running jobs of the name that train.pbs gives them."""
        self.set(display, here=self.folder)
        self.environ(USER='me')
        [name] = re.findall(r'(?m)^#PBS -N (\S+)', (root / 'train.pbs').read_text())
        self.command('qselect', f'[ "$*" = "-u me -N {name} -s QRHW" ] && printf "99.bob2\n100.bob2\n12.bob2\n"')
        self.assertEqual(display.newest_job(), '100.bob2')
        self.command('qselect', 'exit 0')
        message = self.message(display.newest_job)
        self.assertTrue(message.startswith('SystemExit'))
        with self.subTest(kind='design'):
            self.recorded(message=message)
        for age, number in [(300, 200), (100, 150), (200, 300)]:
            path = Path(f'train.{number}.log')
            path.touch()
            os.utime(path, (1e9 - age, 1e9 - age))
        self.assertEqual(display.newest_job(), '150')

    @design('train_display.queue_status')
    def test_queue_status(self):
        def status(state, **info):
            return ''.join(text for text, _ in display.queue_status(info, state))
        since = time.strftime('%a %b %d %H:%M:%S %Y', time.localtime(time.time() - 95.5))
        self.assertIn(status('Q', queue='jupiterq', qtime=since, comment='Not yet'),
                      [f'queued in jupiterq for {wait}  · Not yet' for wait in ('1:35', '1:36')])
        self.assertEqual(status('H', qtime='nonsense'), 'held in ?')
        for state, name in [('W', 'waiting'), ('R', 'starting'), ('B', 'starting'), ('E', 'exiting'),
                            ('S', 'suspended'), ('X', 'state X')]:
            self.assertEqual(status(state, queue='q'), f'{name} in q')


class Watch(DisplayCase):
    """watch() on a clock of its own: each sleep moves on to the next scripted moment."""

    def watch(self, moments, terminal=True, job='7.bob2', pause=6.0):
        """Each moment is (what qstat says, text added to the log or None), or an exception."""
        log, moments = Path(f'train.{job.split(".")[0]}.log'), iter(moments)
        self.info, now = {}, [1000.0]
        log.unlink(missing_ok=True)

        def sleep(seconds):
            now[0] += pause  # Enough for the display to ask qstat again.
            moment = next(moments, None)
            if moment is None:
                raise AssertionError('watch() did not notice the end of the job')
            if isinstance(moment, type):
                raise moment
            self.info, text = moment
            if text is not None:
                with open(log, 'ab') as f:
                    f.write(text.encode() if isinstance(text, str) else text)
        sleep(0)
        self.asked = []
        self.set(display, here=self.folder, qstat=lambda job: self.asked.append(job) or self.info,
                 time=types.SimpleNamespace(monotonic=lambda: now[0], sleep=sleep, time=time.time,
                                            mktime=time.mktime, strptime=time.strptime))
        self.show(terminal)
        with self.handles_interrupts():
            status = display.watch(job)
        self.assertEqual(set(self.asked), {job})
        return status

    queued, running = dict(job_state='Q', queue='jupiterq', comment='Not Running'), dict(job_state='R')

    @staticmethod
    def ended(status):
        return dict(job_state='F', Exit_status=str(status))

    @invariant('train_display.watch')
    def test_follows_a_job_from_the_queue_to_its_end(self):
        self.environ(NO_COLOR='1')
        half = len(training_output) // 2
        status = self.watch([(self.queued, None), (self.queued, None), (self.running, None),
                             (self.running, training_output[:half]), (self.running, None),
                             (self.running, training_output[half:]), (self.running, None),
                             (self.ended(0), 'the last words'), *[(self.ended(0), None)] * 5])
        lines = self.lines()
        self.assertEqual(status, 0)
        for text in ('jupiterq', 'Not Running', '5.5', '2.3', '2.4', 'the last words'):
            self.assertIn(text, self.output.getvalue())
        with self.subTest(kind='design'):
            self.assertIn('queued in jupiterq  · Not Running', self.output.getvalue())
            self.assertEqual(lines[-2:],
                             [' ✓ job 7.bob2 finished after 5:00 of training; wrote model.npz and loss.png', ''])

    @invariant('train_display.watch')
    def test_reads_a_finished_job_to_the_end(self):
        """With PBS no longer knowing the job, and through a pipe."""
        text = 'a\n' * 5000 + 'Lowest\nlast'
        status = self.watch([({}, text), *[({}, None)] * 8], terminal=False, job='7')
        self.assertEqual(self.output.getvalue(), text + '\n')
        self.assertEqual(status, 1)  # Nobody says that it went well.

    @design('train_display.watch')
    def test_last_line(self):
        for state, text, status, expected in [
                (self.ended(0), 'Stopped early\n', 0, ' ✓ job 7.bob2 stopped early; wrote model.npz and loss.png'),
                (self.ended(1), 'Traceback\n', 1, ' ✗ job 7.bob2 ended with exit status 1; see train.7.log'),
                ({}, 'text\n', 1, ' ✗ job 7.bob2 ended with exit status ?; see train.7.log'),
                (self.ended(0), None, 1, ' ✗ job 7.bob2 ended without writing train.7.log (no comment from PBS)'),
                (dict(job_state='F', comment='deleted'), None, 1,
                 ' ✗ job 7.bob2 ended without writing train.7.log (deleted)')]:
            with self.subTest(expected=expected):
                self.assertEqual(self.watch([(state, text), *[(state, None)] * 8]), status)
                self.assertEqual(self.lines()[-2:], [expected, ''])

    @invariant('train_display.watch')
    def test_does_not_stop_while_the_job_runs(self):
        """Even if the log stays silent for a long time."""
        silent = [(self.running, None)] * 100
        self.assertEqual(self.watch([(self.running, 'a\n'), *silent, (self.ended(0), 'b\n'),
                                     *[(self.ended(0), None)] * 8]), 0)
        self.assertIn('b', self.lines())

    @invariant('train_display.watch')
    def test_does_not_ask_pbs_all_the_time(self):
        self.watch([*[(self.queued, None)] * 40, (self.running, 'a\n'), *[(self.running, None)] * 120,
                    Interrupt], pause=0.25)
        self.assertLess(len(self.asked), 8)  # In the 40 seconds that pass here.

    @design('train_display.watch')
    def test_ctrl_c_only_stops_watching(self):
        for moments in ([(self.queued, None), Interrupt], [(self.running, 'a\n'), (self.running, None), Interrupt]):
            with self.subTest(moments=len(moments)):
                self.assertEqual(self.watch(moments), 0)
                self.assertEqual(self.lines()[-2:], [
                    ' ■ stopped watching. Job 7.bob2 keeps running: ./train.sh watch 7 to reattach, '
                    'qdel 7 to cancel', ''])


class Program(DisplayCase):
    @invariant('train_display.__main__')
    def test_command_line(self):
        folder = scratch_project(self.folder)
        (folder / 'transformer.py').write_text('raise SystemExit(5)')
        (folder / 'train.7.log').write_text('from the log\n')
        (folder / 'bin').mkdir()
        for name, script in [('qstat', 'printf "Job Id: 7\n    job_state = F\n    Exit_status = 0\n"'),
                             ('qselect', 'echo 7.bob2')]:
            (folder / 'bin' / name).write_text(f'#!/bin/sh\n{script}\n')
            (folder / 'bin' / name).chmod(0o755)
        self.environ(PATH=f'{folder / "bin"}:{os.environ["PATH"]}')
        for arguments, status, text in [([], 1, 'Usage'), (['nonsense'], 1, 'Usage'), (['run', 'x'], 1, 'Usage'),
                                        (['watch', '7', 'x'], 1, 'Usage'), (['run'], 5, ''),
                                        (['watch', '7'], 0, 'from the log'), (['watch'], 0, 'from the log')]:
            with self.subTest(arguments=arguments):
                run = subprocess.run([sys.executable, '-B', 'train_display.py', *arguments], cwd=folder,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                self.assertEqual(run.returncode, status, run.stdout)
                self.assertIn(text, run.stdout)
