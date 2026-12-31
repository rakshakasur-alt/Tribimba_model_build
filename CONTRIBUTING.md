# Contributing

Thank you for helping. Bug reports, scans that went wrong, documentation and code are all welcome. By taking part you agree to the
[code of conduct](CODE_OF_CONDUCT.md).

- [Report a bug or a bad model](#report-a-bug-or-a-bad-model)
- [Set up](#set-up)
- [Daily work](#daily-work)
- [Rules for a change](#rules-for-a-change)
- [Coding style](#coding-style)
- [Tests](#tests)
- [Measuring models](#measuring-models)
- [Submit a change](#submit-a-change)

## Report a bug or a bad model

Open an [issue](https://github.com/rakshakasur-alt/Tribimba_model_build/issues) with the form that fits. For a bad model the most useful things are
`out/report.json` and `build.log` from the scan folder, or the zip from **Help → Report a problem**. It holds no photos.

Photos of an item help a lot, but they are yours: add them only if you want everybody to see them.

Security problems do not belong in an issue: see [SECURITY.md](SECURITY.md).

## Set up

Windows 10/11 or Linux, Python 3.11, Git. On Linux, first install the system packages listed in the [README](README.md#install-from-source).

```
git clone https://github.com/rakshakasur-alt/Tribimba_model_build.git
cd Tribimba_model_build
python -m venv .venv
.venv\Scripts\activate                 # Linux: source .venv/bin/activate
pip install -r requirements-dev.txt    # the app's packages, pytest, ruff and the C++ compiler (ziglang)
python src/native.py                   # compile the C++ part
python src/cutout.py                   # download the AI models (94 MB); the tests run without them
```

Check that it works: `python src/main.py check`, then `python -m pytest`.

## Daily work

| Task | Command |
|---|---|
| Start the app | `python src/app.py` |
| Build a scan | `python src/main.py build <scan folder>` |
| A scan to play with | `python examples/demo.py` |
| Style check | `python -m ruff check .` |
| All tests, about 5 minutes | `python -m pytest` |
| One test file | `python -m pytest tests/test_mesh.py` |
| After a change in `src/core/*.cpp` | `python src/native.py` (close the app first: Windows locks the library) |

[ARCHITECTURE.md](ARCHITECTURE.md) explains the modules, and has a table of where to change what.

## Rules for a change

1. **Judge it on a small PC.** The target has two cores, 4 GB of memory and no graphics card. A graphics card may only make the same result come sooner.
2. **Fix the cause, for all scans.** No rule for a single scan. If a fix helps one item, measure that it does not harm the others.
3. **Keep the original photos safe.** Never change or move what the user gave us.
4. **Be honest to the user.** A wrong model is never called good. An error says what the user can do about it.
5. **Nothing leaves the PC.** No telemetry, no new network request. Downloads happen on a click, and are checked against a fingerprint.
6. **Raise the version number** `ALGO` or `MESH_ALGO` in `src/main.py` when a step's result changes; otherwise old cached results are taken for new ones.
7. **No scans in Git.** `.gitignore` keeps photos folders and models out; look at `git status` before you commit.
8. **New packages** need a good reason and a licence that fits MIT. Add them to `requirements.txt` with an exact version and to `THIRD_PARTY_NOTICES.txt`. The same goes for AI
   models: many are for research only.

## Coding style

- Python 3.11. `ruff check .` must pass; lines up to 180 characters.
- Every module, class and function has a docstring. Say what it is for, then units, shapes and what comes back, where the name does not tell:

  ```python
  def iou(a, b) -> float:
      """Overlap of two boxes (x, y, w, h): 0 = apart, 1 = the same."""
  ```

- Comments explain *why*, not what: the measurement behind a limit, the case that went wrong without it.
- A deliberate simplification gets `# shortcut: <its limit>`.
- Write for people who don't know the field: short sentences, plain words. This also holds for messages in the app.
- Use what is there before adding something new, and delete what is no longer needed.

## Tests

`tests/` holds one file per module, plus `test_pipeline.py`, which draws a scan of a box and builds it from start to end.

- A bug fix comes with a test that fails without it.
- CI runs all tests on Windows and on Ubuntu. Tests use synthetic photos and known shapes, need no network and no graphics card, and give the same result every time.
- `conftest.py` switches the AI models off and points the settings to a folder of their own. `test_cutout.py` and `test_depth.py` test the code around the models.

## Measuring models

For everything that changes a shape, tests are not enough. `benchmarks/` measures how good a model is:

```
python benchmarks/truth.py --self-check                                       # is the ruler itself right (seconds)
python benchmarks/truth.py --work <empty folder> --only curry --cores 2       # known shape: how much of it is true
python benchmarks/score_scans.py <scans folder> --work <empty folder>         # real scans, before and after a change
```

Judge on `curry`, `dinner`, `thali` and `plate` first, then the rest. Compare numbers and look at the models. The goals and the last results are in
[docs/targets.md](docs/targets.md); a new kind of mistake goes on the list there when it is found, not when it is fixed.

## Submit a change

1. Create a branch from `main`: `git switch -c short-name-of-the-change`.
2. Make small commits. The first line says what is different for the user, in the present tense: *"A napkin under a plate is left out"*.
3. Run `ruff check .` and `pytest`.
4. Add a line under *Unreleased* in [CHANGELOG.md](CHANGELOG.md) when users notice the change, and update the guides in `docs/`.
5. Open a pull request and fill in the form. CI runs the tests again. A maintainer reviews it.

Your contribution is published under the project's [MIT licence](LICENSE).
