# Tests

Run from the project folder. Everything takes about 35 s; nothing is downloaded, submitted to PBS or written to the real `training/`, `model.npz` or `results.txt`.

```sh
.venv/bin/python test                    # all tests, with a verdict on the failures
.venv/bin/python test --changed          # only tests of what changed since the baseline, and of what uses it
.venv/bin/python test softmax            # only tests of one function, or with this word in their name
.venv/bin/python test --intended gelu    # gelu was meant to change: judge the failures accordingly
.venv/bin/python test --accept           # make the present state the new baseline
```

`-x` stops at the first failure that is not acceptable and `-v` shows every failing case. The exit status is 0 if all tests pass or all failures are acceptable. `python -m unittest discover -s test` also works, but gives no verdicts.

## Which failures are acceptable

Every test has one of two labels:

- `@invariant`: a law that any correct version obeys. Derivatives match the function, no position sees the future, training never uses validation text.
- `@design`: the code as it is now, such as this activation, this learning rate or this message. It should fail when you change that choice.

`baseline.json` has a fingerprint of every function, setting and script, so the suite knows what changed and what depends on it.

| Verdict | When | What to do |
|---|---|---|
| NOT ACCEPTABLE | An invariant fails, the code crashes or hangs, or a design test fails although nothing it covers changed | Fix the code |
| UNDECIDED | A design test fails after a change you did not declare, a test no longer fits the code, or new code has no test | Declare the change with `--intended`, fix it, or adapt the test |
| ACCEPTABLE | A design test fails because of a change you declared | Bring the test up to date |

Declaring a function never excuses a broken invariant, and does not cover other functions that changed too.

## Changing something on purpose

1. Change the code and run `.venv/bin/python test --changed`. It prints the `--intended` command for what it cannot decide.
2. Run that command if the change was deliberate. Fix whatever is still NOT ACCEPTABLE.
3. If a formula changed, change it in `reference.py` as well, and update expectations that are written out in the tests.
4. Run it again with `--accept` instead of `--changed`. This records the new values and is refused while anything is left to fix.

If you edit a test that uses `self.recorded(...)`, its old value no longer applies: delete its entry in `baseline.json`, then use `--accept`.

## Adding a test

Put it in the `test_*.py` file for that part of the code, in a class based on `support.Case`, with a label that names what it covers. The suite reports functions that no label names. Use `@invariant` only for what must survive a redesign; exact texts, sizes and counts belong under `@design`, or in `with self.subTest(kind='design'):`.

## Do the tests notice mistakes?

`.venv/bin/python test/mutate.py softmax adam` plants small errors one at a time in a temporary copy (`+` for `-`, a dropped term, swapped arguments, ...) and prints those that no test noticed. Use it after adding code. For everything it takes about 7,000 runs, a quarter of an hour with `-j 30`.

## Files

| File | |
|---|---|
| `__main__.py`, `triage.py` | Runner, and the rules behind the verdicts |
| `support.py` | Labels, base class, numerical derivatives |
| `reference.py` | The formulas of `transformer.tex` as plain loops, independent of `transformer.py` |
| `test_operations.py`, `test_derivatives.py`, `test_combinations.py` | The math: each step, each derivative, and their combinations |
| `test_training.py`, `test_model_file.py`, `test_data.py`, `test_generate.py`, `test_display.py`, `test_scripts.py` | The rest of the code |
| `test_settings.py`, `test_triage.py` | Settings and signatures; the suite's own tools |
| `baseline.json` | The last accepted state |
| `mutate.py` | Plants errors to test the tests |
