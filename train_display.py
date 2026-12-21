"""Show training as it happens, whether it runs here or as a PBS job.

Usage (train.sh calls these; standard library only):
  python train_display.py run            train here with transformer.py. Ctrl-C stops
                                         training early and still saves the best weights.
  python train_display.py watch [job]    follow a PBS job: its place in the queue, then its
                                         log until it ends. Ctrl-C stops watching only; the
                                         job keeps running. With no job, picks your newest
                                         numpy-llm job, or else the newest train.*.log here.

On a terminal it prints a table of evaluations under a live footer: a progress bar,
recent training loss, learning rate, time per step, time left, and a sparkline of the
validation loss. Set NO_COLOR to drop the colours. When the output is not a terminal,
the training output passes through unchanged.
"""

import os
import re
import selectors
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

here = Path(__file__).resolve().parent
progress_seconds = '1'  # TRAIN_PROGRESS for training here; train.pbs sets its own.

grad_line = re.compile(r'^(\S+)\s+relative gradient error\s+(\S+)')
progress_line = re.compile(
    r'^progress step (\d+)/(\d+)\s+loss (\S+)\s+lr (\S+)\s+time (\S+)')
eval_line = re.compile(r'^\s*(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$')
job_line = re.compile(r'^job (\S+) on (\S+), (\d+) threads, start (\S+)')
spinner = '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'
blocks = '▁▂▃▄▅▆▇█'


def clock(seconds):
    seconds = int(seconds)
    h, rest = divmod(seconds, 3600)
    return f'{h}:{rest // 60:02}:{rest % 60:02}' if h else f'{rest // 60}:{rest % 60:02}'


class Display:
    def __init__(self, title):
        self.tty = sys.stdout.isatty()
        self.color = self.tty and 'NO_COLOR' not in os.environ
        self.title = title
        self.footer_height = 0
        self.ticks = 0
        self.phase = 'starting'
        self.status = None  # Replaces the footer, e.g. while the job is queued.
        self.grad_errors = []
        self.evals = []  # (step, train, valid)
        self.best = None  # (step, valid)
        self.step = self.total = self.loss = self.lr = self.elapsed = None
        self.started = False
        self.stopped_early = False

    # Output --------------------------------------------------------------------
    def style(self, text, code):
        return f'\033[{code}m{text}\033[0m' if self.color and code else text

    def line(self, parts):
        """Join (text, style) parts, cut to the terminal width."""
        width = shutil.get_terminal_size((100, 24)).columns - 1
        out, used = [], 0
        for text, code in parts:
            text = text[:max(width - used, 0)]
            used += len(text)
            out.append(self.style(text, code))
        return ''.join(out)

    def clear_footer(self):
        if self.footer_height:
            sys.stdout.write('\r' + '\033[A' * (self.footer_height - 1) + '\033[J')
            self.footer_height = 0

    def emit(self, *parts):
        """Print one permanent line above the footer."""
        if not self.tty:
            return
        self.clear_footer()
        sys.stdout.write(self.line(parts) + '\n')
        self.draw()

    def draw(self):
        if not self.tty:
            return
        self.clear_footer()
        lines = [self.line(parts) for parts in self.footer()]
        sys.stdout.write('\n'.join(lines))
        sys.stdout.flush()
        self.footer_height = len(lines)

    def tick(self):
        self.ticks += 1
        self.draw()

    def start(self):
        if self.tty and not self.started:
            self.started = True
            self.emit((self.title, '1'))

    def finish(self, *parts):
        if self.tty:
            self.clear_footer()
            if parts:
                sys.stdout.write(self.line(parts) + '\n')
            sys.stdout.flush()

    # Footer --------------------------------------------------------------------
    def footer(self):
        spin = spinner[self.ticks % len(spinner)]
        if self.status:
            return [[(f' {spin} ', '36')] + self.status]
        rows = []
        if self.total and self.step is not None:
            frac = self.step / self.total
            width = max(10, min(40, shutil.get_terminal_size((100, 24)).columns - 40))
            filled = round(frac * width)
            rows.append([(' ' + '━' * filled, '36'), ('─' * (width - filled), '2'),
                         (f' {frac:6.1%}', '1'),
                         (f'  step {self.step:,} of {self.total:,}', '')])
        stats = []
        if self.phase != 'training':
            stats += [(f' {spin} {self.phase}', '33')]
        if self.loss is not None:
            per_step = self.elapsed / self.step if self.step else 0
            left = per_step * (self.total - self.step)
            stats += [(' loss ', '2'), (f'{self.loss:.4f}', '1'),
                      ('  lr ', '2'), (f'{self.lr:.2e}', ''),
                      ('  ', ''), (f'{per_step:.2f} s/step', ''),
                      ('  elapsed ', '2'), (clock(self.elapsed), ''),
                      ('  left ', '2'), (f'~{clock(left)}', '')]
        if stats:
            rows.append(stats)
        if self.evals:
            values = [v for _, _, v in self.evals]
            room = max(8, shutil.get_terminal_size((100, 24)).columns - 60)
            values = values[-room:]
            lo, hi = min(values), max(values)
            spark = ''.join(blocks[int((v - lo) / (hi - lo + 1e-12) * (len(blocks) - 1))]
                            for v in values)
            step, val = self.best
            rows.append([(' valid ', '2'), (spark, '36'), ('  best ', '2'),
                         (f'{val:.4f}', '32;1'),
                         (f' at step {step:,} (perplexity {2.718281828459045**val:.2f})', '')])
        return rows or [[(f' {spin} {self.phase}', '33')]]

    # Parsing -------------------------------------------------------------------
    def feed(self, text):
        text = text.rstrip('\n')
        if m := progress_line.match(text):
            self.step, self.total = int(m[1]), int(m[2])
            self.loss, self.lr, self.elapsed = float(m[3]), float(m[4]), float(m[5])
            self.phase = 'training'
            self.draw()
            return
        if not self.tty:
            print(text, flush=True)
            return
        if m := grad_line.match(text):
            self.grad_errors.append(float(m[2]))
            self.phase = f'checking derivatives ({m[1]})'
            self.draw()
        elif text == 'Causality check passed':
            worst = max(self.grad_errors, default=float('nan'))
            self.emit((' ✓ ', '32;1'), ('derivatives match finite differences ', ''),
                      (f'({len(self.grad_errors)} weights, largest relative error {worst:.1e})',
                       '2'), ('; causality check passed', ''))
            self.phase = 'opening the training data'
        elif text.startswith('Trainable parameters:'):
            count = int(text.split(':')[1])
            self.emit((' ✓ ', '32;1'), (f'{count:,} trainable parameters', ''))
            self.phase = 'evaluating step 0'
        elif text.startswith(' step') and 'valid' in text:
            self.emit(('', ''))
            self.emit((f'   {"step":>7}  {"train":>8}  {"valid":>8}  {"perplexity":>10}', '1'))
        elif (m := eval_line.match(text)) and self.is_number(m[2], m[3], m[4]):
            self.eval_row(int(m[1]), float(m[2]), float(m[3]), float(m[4]))
        elif text.startswith('Stopped early'):
            self.emit((' ■ stopped early: ', '33;1'), ('keeping the best weights so far', ''))
            self.stopped_early = True
            self.phase = 'saving the best weights'
        elif text.startswith('Lowest validation loss'):
            self.emit(('', ''))
            self.emit((' ' + text, '1'))
            self.phase = 'saving the best weights'
        elif text.startswith('Saved the step'):
            self.emit((' ✓ ', '32;1'), (text[0].lower() + text[1:], ''))
            self.phase = 'writing loss.png'
        elif m := job_line.match(text):
            self.emit((' running on ', '2'), (m[2], '1'), (f' with {m[3]} threads, started ', '2'),
                      (m[4].replace('T', ' ')[:19], ''))
            self.phase = 'checking derivatives'
        else:
            self.emit((text, ''))

    @staticmethod
    def is_number(*texts):
        try:
            [float(t) for t in texts]
            return True
        except ValueError:
            return False

    def eval_row(self, step, train, valid, perplexity):
        previous = self.evals[-1][2] if self.evals else None
        self.evals.append((step, train, valid))
        parts = [(f'   {step:>7,}  {train:8.4f}  {valid:8.4f}  {perplexity:10.2f}', '')]
        if previous is not None:
            change = valid - previous
            parts.append((f'  {change:+.4f}', '32' if change < 0 else '31'))
        if self.best is None or valid < self.best[1]:
            self.best = (step, valid)
            parts.append(('  ★ best', '32;1'))
        self.emit(*parts)
        if self.total and step >= self.total:
            self.phase = 'saving the best weights'
        elif self.step is None:
            self.phase = 'training'


class Lines:
    """Split bytes into lines as they arrive."""

    def __init__(self):
        self.buffer = b''

    def push(self, data):
        self.buffer += data
        *lines, self.buffer = self.buffer.split(b'\n')
        return [line.decode('utf-8', 'replace') for line in lines]

    def rest(self):
        rest, self.buffer = self.buffer, b''
        return [rest.decode('utf-8', 'replace')] if rest else []


def run():
    """Train here, drawing the output of transformer.py."""
    d = Display(f'numpy-llm · training on {socket.gethostname().split(".")[0]} '
                '(Ctrl-C stops early and keeps the best weights)')
    env = dict(os.environ)
    if d.tty:
        env['TRAIN_PROGRESS'] = progress_seconds

    def interrupted(*_):  # The terminal sends Ctrl-C to transformer.py too.
        d.phase = 'stopping: saving the best weights'  # Drawn at the next tick.
    signal.signal(signal.SIGINT, interrupted)

    d.start()
    proc = subprocess.Popen([sys.executable, '-u', 'transformer.py'], cwd=here, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    selector = selectors.DefaultSelector()
    selector.register(proc.stdout, selectors.EVENT_READ)
    lines = Lines()
    while True:
        if selector.select(timeout=0.25):
            data = os.read(proc.stdout.fileno(), 65536)
            if not data:
                break
            for text in lines.push(data):
                d.feed(text)
        d.tick()
    for text in lines.rest():
        d.feed(text)
    code = proc.wait()
    if code == 0:
        d.finish((' ✓ ', '32;1'), ('training stopped early' if d.stopped_early else 'training finished', '1'),
                 (f' in {clock(d.elapsed)}' if d.elapsed else '', ''),
                 ('; wrote model.npz and loss.png', '2'))
    else:
        d.finish((' ✗ ', '31;1'), (f'training exited with status {code}', '1'))
    return code


def qstat(job):
    """Return the fields of `qstat -x -f job`, or {} once PBS no longer knows the job."""
    result = subprocess.run(['qstat', '-x', '-f', job], capture_output=True, text=True)
    info, key = {}, None
    for text in result.stdout.splitlines():
        if text.startswith('\t') and key:
            info[key] += text.strip()
        elif ' = ' in text:
            key, _, value = text.strip().partition(' = ')
            info[key] = value
    return info


def newest_job():
    user = os.environ.get('USER', '')
    result = subprocess.run(['qselect', '-u', user, '-N', 'numpy-llm', '-s', 'QRHW'],
                            capture_output=True, text=True)
    jobs = result.stdout.split()
    if jobs:
        return max(jobs, key=lambda j: int(j.split('.')[0]))
    logs = sorted(here.glob('train.*.log'), key=lambda p: p.stat().st_mtime)
    if logs:
        return logs[-1].name.split('.')[1]
    sys.exit('No numpy-llm job or train.*.log found: give a job id, e.g. ./train.sh watch 46500')


def watch(job):
    """Follow a PBS job: wait while it is queued, then draw its log until it ends."""
    number = job.split('.')[0]
    log = here / f'train.{number}.log'
    d = Display(f'numpy-llm · PBS job {job} (Ctrl-C stops watching; the job keeps running)')
    d.start()
    info, checked, f, lines = {}, 0.0, None, Lines()
    try:
        while True:
            if time.monotonic() - checked > (15 if f else 5):
                info, checked = qstat(job), time.monotonic()
            state = info.get('job_state', 'gone')
            if f is None and log.exists():
                f = open(log, 'rb')
                d.status = None
            if f is not None:
                data = f.read()
                for text in lines.push(data):
                    d.feed(text)
                if not data and state in ('F', 'gone') and time.monotonic() - checked < 15:
                    for text in lines.rest():
                        d.feed(text)
                    break
            elif state in ('F', 'gone'):
                d.finish((' ✗ ', '31;1'), (f'job {job} ended without writing {log.name}', '1'),
                         (f' ({info.get("comment", "no comment from PBS")})', '2'))
                return 1
            else:
                d.status = queue_status(info, state)
            d.tick()
            time.sleep(0.25)
    except KeyboardInterrupt:
        d.finish((' ■ stopped watching. ', '33;1'),
                 (f'Job {job} keeps running: ./train.sh watch {number} to reattach, '
                  f'qdel {number} to cancel', ''))
        return 0
    finally:
        if f is not None:
            f.close()
    status = info.get('Exit_status', '?')
    if status == '0':
        d.finish((' ✓ ', '32;1'), (f'job {job} ' + ('stopped early' if d.stopped_early else 'finished'), '1'),
                 (f' after {clock(d.elapsed)} of training' if d.elapsed else '', ''),
                 ('; wrote model.npz and loss.png', '2'))
        return 0
    d.finish((' ✗ ', '31;1'), (f'job {job} ended with exit status {status}', '1'),
             (f'; see {log.name}', '2'))
    return 1


def queue_status(info, state):
    names = {'Q': 'queued', 'H': 'held', 'W': 'waiting', 'R': 'starting', 'B': 'starting',
             'E': 'exiting', 'S': 'suspended'}
    parts = [(names.get(state, f'state {state}'), '33;1'),
             (f' in {info.get("queue", "?")}', '')]
    try:
        since = time.mktime(time.strptime(info['qtime'], '%a %b %d %H:%M:%S %Y'))
        parts.append((f' for {clock(time.time() - since)}', ''))
    except (KeyError, ValueError):
        pass
    if comment := info.get('comment'):
        parts.append((f'  · {comment}', '2'))
    return parts


if __name__ == '__main__':
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)  # Quiet exit when piped into head.
    mode = sys.argv[1] if len(sys.argv) > 1 else ''
    if mode == 'run' and len(sys.argv) == 2:
        sys.exit(run())
    if mode == 'watch' and len(sys.argv) <= 3:
        sys.exit(watch(sys.argv[2] if len(sys.argv) == 3 else newest_job()))
    sys.exit(__doc__)
