# Releasing

For maintainers. A version tag builds, tests, signs and publishes the Windows installer (`.github/workflows/release.yml`).

## Before

1. All tests pass on `master`, and `ruff check .` is clean.
2. `python benchmarks/truth.py --work <empty folder> --cores 2`: no known item got worse than in [targets.md](targets.md).
3. Scan a real item with the phone and build it, with and without **Use graphics card**.
4. The AI model files listed in `src/cutout.py` (`FILES`, `DEPTH_FILES`) lie in the `models-1` branch. Test it: delete `src/models` and run `python src/cutout.py`.
5. Raise the version in `src/util.py` (`__version__`) and `pyproject.toml`.
6. In `CHANGELOG.md`, rename *Unreleased* to the version and its date.

## Release

```
git tag v1.0.0
git push origin v1.0.0
```

The installer is signed when the repository has the variables `SIGNPATH_ORGANIZATION_ID` and `SIGNPATH_PROJECT_SLUG` and the secret `SIGNPATH_API_TOKEN`. Without them it is
built unsigned, and the app's own updater refuses it on purpose. To switch the updater on, set `UPDATE_REPO` in `src/updater.py`.

## Build the installer by hand

```
pip install -r requirements.txt "pyinstaller>=6.10,<7" ziglang==0.17.1
python src/cutout.py
python src/native.py
pyinstaller --noconfirm installer/photogrammetry.spec                    # -> dist/Photogrammetry
ISCC.exe /DAppVersion=1.0.0 installer\setup.iss                          # Inno Setup 6 -> installer/Output
```

Start `dist/Photogrammetry/Photogrammetry.exe` on a PC without Python before you publish it.

On Linux, first `sudo apt install binutils libpython3.11`; then the same first four commands make `dist/Photogrammetry/Photogrammetry` (0.9 GB) for that system and newer ones. The release workflow builds the Windows installer only.

## New AI model files

`tools/export_cutout.py` and `tools/export_depth.py` make them from the published weights; the head of each file says what they need. Put the results into the branch, then
their SHA-256 into `src/cutout.py`. Never change a file that a published version downloads: give it a new name.
