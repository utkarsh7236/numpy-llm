"""run.sh, train.sh, train_watch_progress.sh and train.pbs, with stand-ins for python, pip and qsub.

Nothing is installed, submitted or trained: the stand-ins only note how they were called."""

import os
import pty
import re
import shutil
import subprocess

from support import Case, design, invariant, scratch_project

import train_display


class ScriptCase(Case):
    def setUp(self):
        super().setUp()
        self.project, self.bin, self.calls = (self.folder / name for name in ('project', 'bin', 'calls'))
        for folder in (self.project, self.bin, self.project / 'training'):
            folder.mkdir()
        scratch_project(self.project)
        (self.project / 'training/train.txt').touch()
        note = 'echo "$(basename "$0") $*" >> "$CALLS"\n'
        stop = 'case "$*" in $FAIL) exit 3 ;; esac\n'
        self.program(self.bin / 'fake-python', note.replace('$(basename "$0")', 'python') + stop)
        self.program(self.bin / 'qsub', note + stop + 'echo 7.bob2')
        self.program(self.bin / 'pip', note + stop)
        self.program(self.bin / 'python3', note + stop + 'mkdir -p .venv/bin\n'  # python3 -m venv .venv
                     'cp "$(dirname "$0")/fake-python" .venv/bin/python\ncp "$(dirname "$0")/pip" .venv/bin/pip')
        (self.project / '.venv/bin').mkdir(parents=True)
        self.program(self.project / '.venv/bin/python', (self.bin / 'fake-python').read_text())

    def program(self, path, script):
        path.write_text(script if script.startswith('#!') else f'#!/bin/sh\n{script}\n')
        path.chmod(0o755)

    def run_script(self, *command, fail='', stdout=subprocess.PIPE, **environment):
        """Run a command. Returns its exit status, its output and the calls it made. Calls
        that match the pattern fail end with status 3."""
        self.calls.write_text('')
        environment = dict(PATH=f'{self.bin}:/usr/bin:/bin', CALLS=str(self.calls), FAIL=fail, **environment)
        run = subprocess.run(command, cwd=self.folder, env=environment, text=True, stdin=subprocess.DEVNULL,
                             stdout=stdout, stderr=subprocess.PIPE)
        self.errors = re.sub(r'line \d+: ', '', run.stderr.replace(str(self.folder), '<folder>'))
        return run.returncode, (run.stdout or '') + run.stderr, self.calls.read_text().splitlines()

    def assertCalls(self, calls, *expected):
        """The calls in order. Each has to contain the given words."""
        self.assertEqual(len(calls), len(expected), calls)
        for call, words in zip(calls, expected):
            self.assertTrue(set(words.split()) <= set(call.split()), f'{words} is not in {call}')

    def assertReplacesTheShell(self, *command, **environment):
        """Python has to be the process that was started, or signals would not reach it."""
        self.program(self.project / '.venv/bin/python', '#!/bin/bash\necho "$PPID $*" >> "$CALLS"')
        calls = self.run_script(*command, **environment)[2]
        self.assertEqual(calls[-1].split()[0], str(os.getpid()), calls)


class Train(ScriptCase):
    def train(self, *arguments, **options):
        return self.run_script('project/train.sh', *arguments, **options)

    @design('train.sh')
    def test_commands(self):
        run, watch = 'python -I train_display.py run', 'python -I train_display.py watch'
        for arguments, calls in [
                ([], ['qsub train.pbs']), (['submit'], ['qsub train.pbs']),
                (['submit', '-q', 'other'], ['qsub -q other train.pbs']),
                (['-l', 'walltime=12:00:00'], ['qsub -l walltime=12:00:00 train.pbs']),
                (['local'], [run, 'python generate.py --tokens 2000']), (['train'], [run]),
                (['watch'], [f'{watch} ']), (['watch', '7'], [f'{watch} 7'])]:
            with self.subTest(arguments=arguments):
                status, output, called = self.train(*arguments)
                self.assertEqual((status, [call.strip() for call in called]),
                                 (0, [call.strip() for call in calls]), output)
                self.assertEqual('Submitted PBS job 7.bob2' in output, 'qsub' in calls[0])

    @design('train.sh')
    def test_other_words_print_the_usage(self):
        status, _, calls = self.train('nonsense')
        self.assertEqual((status, calls), (2, []))
        self.recorded(errors=self.errors)

    @design('train.sh')
    def test_watches_a_submitted_job_on_a_terminal(self):
        terminal, other_end = pty.openpty()
        self.addCleanup(os.close, terminal)
        _, _, calls = self.train(stdout=other_end)
        os.close(other_end)
        self.assertEqual(calls, ['qsub train.pbs', 'python -I train_display.py watch 7.bob2'])

    @invariant('train.sh')
    def test_makes_what_is_missing_first(self):
        """The environment and the data, before training or submitting."""
        for command, last in [('train', 'python train_display.py run'), ('submit', 'qsub train.pbs')]:
            with self.subTest(command=command):
                (self.project / 'training/train.txt').unlink(missing_ok=True)
                (self.project / '.venv/bin/python').unlink()
                calls = self.train(command)[2]
                self.assertCalls(calls, 'python3 -m venv .venv', 'pip install numpy matplotlib pyarrow',
                                 'python prepare_data.py', last)

    @invariant('train.sh')
    def test_a_failure_ends_the_script(self):
        """No sampling from an old model after failed training, no job without data."""
        status, _, calls = self.train('local', fail='*train_display*')
        self.assertEqual((status, len(calls)), (3, 1), calls)
        (self.project / 'training/train.txt').unlink()
        for command in ('local', 'train', 'submit'):
            with self.subTest(command=command):
                status, _, calls = self.train(command, fail='*prepare_data*')
                self.assertEqual(status, 3)
                self.assertCalls(calls, 'prepare_data.py')
        (self.project / '.venv/bin/python').unlink()
        for step, n in [('*venv*', 1), ('install*', 2)]:
            with self.subTest(step=step):
                status, _, calls = self.train(fail=step)
                self.assertEqual((status, len(calls)), (3, n), calls)

    @design('train.sh')
    def test_explains_a_failed_submission(self):
        status, output, _ = self.train(fail='*train.pbs')
        self.assertEqual((status, output.count('Submitted')), (1, 0))
        self.recorded(errors=self.errors)

    @design('train.sh')
    def test_memory_settings(self):
        """Its own unless some are set already."""
        self.program(self.project / '.venv/bin/python', 'echo "$GLIBC_TUNABLES $NUMPY_MADVISE_HUGEPAGE"')
        mine = dict(GLIBC_TUNABLES='mine', NUMPY_MADVISE_HUGEPAGE='1')
        self.assertEqual(self.train('train', **mine)[1], 'mine 1\n')
        self.recorded(settings=self.train('train')[1])

    @design('train.sh')
    def test_thread_settings(self):
        """16 threads with a single-threaded OpenBLAS each, for training here only."""
        self.program(self.project / '.venv/bin/python',
                     'echo "$TRAIN_THREADS $OPENBLAS_NUM_THREADS $OMP_NUM_THREADS"')
        self.assertEqual(self.train('train')[1], '16 1 1\n')
        self.assertEqual(self.train('train', TRAIN_THREADS='4')[1], '4 1 1\n')

    @design('train.sh')
    def test_sampling_replaces_the_shell(self):
        self.assertReplacesTheShell('project/train.sh', 'local')


class Watch(ScriptCase):
    @design('train_watch_progress.sh')
    def test_watches_the_given_or_newest_job(self):
        script = 'project/train_watch_progress.sh'
        watch = 'python -I train_display.py watch'
        for arguments, call in [([], watch), (['49001'], f'{watch} 49001')]:
            with self.subTest(arguments=arguments):
                status, _, calls = self.run_script(script, *arguments)
                self.assertEqual((status, [c.strip() for c in calls]), (0, [call]))


class Run(ScriptCase):
    def chat(self, *arguments, **options):
        return self.run_script('project/run.sh', *arguments, **options)

    @design('run.sh')
    def test_starts_a_chat_with_the_given_options(self):
        (self.project / 'model.npz').touch()
        self.assertEqual(self.chat()[::2], (0, ['python generate.py --chat --tokens 2000']))
        self.assertEqual(self.chat('--raw', '--tokens', '5')[2],
                         ['python generate.py --chat --tokens 2000 --raw --tokens 5'])

    @design('run.sh')
    def test_chat_replaces_the_shell(self):
        (self.project / 'model.npz').touch()
        self.assertReplacesTheShell('project/run.sh')

    @invariant('run.sh')
    def test_needs_a_trained_model(self):
        status, _, calls = self.chat()
        self.assertEqual((status, calls), (1, []))
        with self.subTest(kind='design'):
            self.recorded(errors=self.errors)

    @invariant('run.sh')
    def test_makes_a_missing_environment(self):
        (self.project / 'model.npz').touch()
        (self.project / '.venv/bin/python').unlink()
        for step, n in [('*venv*', 1), ('install*', 2)]:
            with self.subTest(fails=step):
                status, _, calls = self.chat(fail=step)
                self.assertEqual((status, len(calls)), (3, n), calls)
                shutil.rmtree(self.project / '.venv', ignore_errors=True)
        self.assertCalls(self.chat()[2], 'python3 -m venv .venv', 'pip install numpy matplotlib pyarrow',
                         'python generate.py --chat')


class Job(ScriptCase):
    def submit(self, **options):
        """Run train.pbs the way PBS does: from another folder, with its variables set."""
        options = dict(PBS_O_WORKDIR=str(self.project), PBS_JOBID='777.bob2', **options)
        return self.run_script('bash', str(self.project / 'train.pbs'), **options)

    @design('train.pbs')
    def test_what_it_asks_pbs_for(self):
        lines = (self.project / 'train.pbs').read_text().splitlines()
        self.recorded(directives=[line for line in lines if line.startswith('#PBS')])

    @design('train.pbs')
    def test_settings_for_the_program(self):
        self.program(self.project / '.venv/bin/python', 'echo "python $*" >> "$CALLS"\nenv')
        names = ('TRAIN_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MPLBACKEND', 'TRAIN_PROGRESS',
                 'GLIBC_TUNABLES', 'NUMPY_MADVISE_HUGEPAGE')
        for cores, threads in [({'NCPUS': '6'}, '6'), ({}, '16')]:
            with self.subTest(cores=cores):
                status, _, calls = self.submit(**cores)
                self.assertEqual((status, calls), (0, ['python -u transformer.py']))
                log = (self.project / 'train.777.log').read_text()
                found = dict(line.split('=', 1) for line in log.splitlines()[1:])
                # One thread per core, each with a single-threaded OpenBLAS.
                self.assertEqual([found[name] for name in names[:3]], [threads, '1', '1'])
                self.recorded(settings={name: found[name] for name in names[3:]})

    @invariant('train.pbs', 'train_display.job_line')
    def test_display_understands_its_first_line(self):
        self.submit(NCPUS='6')
        first = (self.project / 'train.777.log').read_text().splitlines()[0]
        self.assertEqual(train_display.job_line.match(first).group(1, 3), ('777.bob2', '6'))

    @invariant('train.pbs')
    def test_signals_reach_python(self):
        """Or qdel would not let it save the weights."""
        self.assertReplacesTheShell('bash', str(self.project / 'train.pbs'),
                                    PBS_O_WORKDIR=str(self.project), PBS_JOBID='777.bob2')

    @invariant('train.pbs')
    def test_fails_without_its_requirements(self):
        self.assertEqual(self.submit(fail='*transformer.py')[0], 3)
        shutil.copy(self.project / 'train.pbs', self.folder)
        full = dict(PBS_O_WORKDIR=str(self.project), PBS_JOBID='777.bob2')
        for variable, value in [('PBS_O_WORKDIR', None), ('PBS_O_WORKDIR', '/no/such/folder'), ('PBS_JOBID', None)]:
            with self.subTest(variable=variable, value=value):
                given = {name: text for name, text in {**full, variable: value}.items() if text is not None}
                status, _, calls = self.run_script('bash', 'train.pbs', **given)
                self.assertNotEqual(status, 0)
                self.assertEqual(calls, [])
                with self.subTest(kind='design'):
                    self.recorded(**{f'{variable} {value}': self.errors})
        for name in ('training/train.txt', '.venv/bin/python'):
            with self.subTest(missing=name):
                shutil.move(self.project / name, 'away')
                status, _, calls = self.submit()
                shutil.move('away', self.project / name)
                self.assertEqual((status, calls), (1, []))
                with self.subTest(kind='design'):
                    self.recorded(log=(self.project / 'train.777.log').read_text())
