# Photogrammetry

[![CI](https://github.com/rakshakasur-alt/Tribimba_model_build/actions/workflows/ci.yml/badge.svg)](https://github.com/rakshakasur-alt/Tribimba_model_build/actions/workflows/ci.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3119/)

**Turn photos, a video or a live phone camera into a measured, textured 3D model, on a normal PC without a graphics card.**
For Windows and Linux. Everything runs on your computer. Nothing is uploaded, and there is no account.

![Two photos of a bowl of curry, the 3D model from the same places, and its shape without colours](docs/images/demo.jpg)

*Left: photos. Middle: the finished model, seen from the same places. Right: its shape without colours. Made with [`examples/demo.py`](examples/demo.py) in Draft quality;
the bowl is drawn by the computer.*

- [Why this project](#why-this-project)
- [Features](#features)
- [Requirements](#requirements)
- [Install](#install)
- [Quick start](#quick-start)
- [Command line](#command-line)
- [How it works](#how-it-works)
- [Measured results](#measured-results)
- [Known limits](#known-limits)
- [Project layout](#project-layout)
- [Documentation](#documentation)
- [Privacy and security](#privacy-and-security)
- [Contributing](#contributing)
- [Licence](#licence)

## Why this project

Most photogrammetry programs want a strong graphics card and a lot of memory, or send your photos to a server. This one is made for the PC
people already have: **two cores, 4 GB of memory, no graphics card**. It guides you while you take the photos, says honestly when a model
went wrong, and gives real sizes in millimetres.

It is tuned for things that stand on a table, and first of all for **filled dishes**: bowls, plates and trays with food.

## Features

- **Guided capture with your phone.** Scan a QR code and walk round the item: photos are taken by themselves when the picture is sharp and
  the view is new. No app to install on the phone.
- **Import** photos, a folder or a video you already have.
- **Real sizes** from a printed mat, or from one measurement you type in.
- **Small AI models** (94 MB in all) cut the item out of its background and help with plain surfaces. They run on your PC.
- **Every model is checked** against its own photos and called *good*, *usable* or *failed*, with what to do about it.
- **Step by step.** Stop after any of the 8 steps, look at the result, change a setting, paint on a mask or edit the shape in Blender, then go on.
- **Exports:** GLB, OBJ, PLY, STL, 3MF, and USDZ as an add-on.
- **Optional graphics card** (Windows). One tick box moves the AI models onto it. Without the tick the card is not touched.
- **A full command line**, so that other programs can drive it.

## Requirements

|             | Minimum                      | Recommended |
|-------------|------------------------------|-------------|
| Processor   | 2 cores                      | 4 cores     |
| Memory      | 4 GB                         | 8 GB        |
| Free disk   | 2 GB                         | 5 GB        |
| Graphics    | built in, DirectX 11 / OpenGL 3.3 (for the 3D preview only) | |
| Screen      | 1366 × 768                   |             |
| System      | Windows 10/11 64-bit, or Linux 64-bit (Ubuntu 22.04, Debian 12 or newer) | |

A phone is optional; any recent Android or iPhone browser will do. **Tools → Check my PC** tells you how your PC does.

## Install

### Installer

Get the file for your system from the [latest release](https://github.com/rakshakasur-alt/Tribimba_model_build/releases/latest).

**Windows 10/11:** run `PhotogrammetrySetup-<version>.exe`. No admin rights are needed; it installs for you only, unless you choose "all users".
The installer is not signed yet, so Windows shows a blue notice ("Windows protected your PC"): choose *More info → Run anyway*.

**Ubuntu 22.04 or newer, Debian 12 or newer** (64-bit Intel or AMD): open `photogrammetry_<version>_amd64.deb` with the software installer, or run

```
sudo apt install ./photogrammetry_*_amd64.deb
```

Then start **Photogrammetry** from the menu, or type `photogrammetry`. To remove it: `sudo apt remove photogrammetry`. On other Linux systems, install from source.

To check a download, compare its SHA-256 with `checksums.txt` on the release page: `certutil -hashfile <file> SHA256` on Windows, `sha256sum <file>` on Linux.

### Install from source

You need [Git](https://git-scm.com) and [Python 3.11](https://www.python.org/downloads/release/python-3119/); the packages and add-ons are pinned and tested with this version.

**Windows**

```
git clone https://github.com/rakshakasur-alt/Tribimba_model_build.git
cd Tribimba_model_build
python -m venv .venv
.venv\Scripts\activate
```

**Linux** (64-bit Intel or AMD. Tested on Ubuntu 24.04; it needs glibc 2.34 or newer, as in Ubuntu 22.04 and Debian 12)

```
sudo add-apt-repository ppa:deadsnakes/ppa      # Ubuntu only: it has no Python 3.11 of its own
sudo apt install git python3.11-venv libegl1 libgl1 libdbus-1-3 libfontconfig1 libsm6 libxext6 libxkbcommon-x11-0 \
     libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-xkb1
git clone https://github.com/rakshakasur-alt/Tribimba_model_build.git
cd Tribimba_model_build
python3.11 -m venv .venv
source .venv/bin/activate
```

**Then, on both**

```
pip install -r requirements.txt
python src/cutout.py            # downloads the AI models, once (94 MB)
pip install ziglang==0.17.1
python src/native.py            # compiles the C++ part, once (about a minute)

python src/main.py check        # is everything there?
python src/app.py               # start the app
```

On Linux the AI models always run on the processor: **Use graphics card** needs DirectX 12, so the box is greyed out there. If the phone can't open the
page, allow the port in your firewall: `sudo ufw allow 8443/tcp`.

macOS is not supported.

## Quick start

1. **Print the mat:** *File → Print mat*, at 100 % / actual size. Measure the 100 mm bar on it. No printer? Put the item on a table with some
   pattern and type in its height after the build.
2. **Scan:** put the item in the middle, click **+ New scan**, scan the QR code with your phone and follow the three steps on its screen. Or
   drag your own photos onto the window: at least 20, better 40 to 80, from all round, in small steps, from low down and from above.
3. **Build:** press **Build**. The view on the right fills up while it works. After a few minutes the model lies in the scan's `out` folder.

No item at hand? `python examples/demo.py` draws its own photos and builds a bowl of curry from them.

The whole way in detail: [User guide](docs/user-guide.md).

## Command line

```
python src/main.py build my-photos/ --known height=95mm --formats glb,stl
python src/main.py build "Documents/Photogrammetry Scans/Mug" --quality high
python src/main.py export "Documents/Photogrammetry Scans/Mug" --formats usdz --to D:\Models
```

Without the mat, the first command asks you to draw a box round the item on the first photo.

All commands, options, exit codes and the JSON output for other programs: [Command line](docs/command-line.md).

## How it works

| Step | | What happens |
|---|---|---|
| 1 | Loading photos | read, shrink, look for the mat |
| 2 | Finding features | striking points in every photo (SIFT) |
| 3 | Matching photos | the same point in different photos |
| 4 | Solving cameras | from where each photo was taken (structure from motion, own code) |
| 5 | Cutting out the item | SAM 2.1 tiny finds the outlines, the photos correct each other, the table is found |
| 6 | Carving the shape | the distance of every spot is measured by comparing photos (C++), then joined into one surface |
| 7 | Painting colours | the photos become the texture; the finished model is checked against them |
| 8 | Saving files | the formats you ticked |

The design behind it: [ARCHITECTURE.md](ARCHITECTURE.md).

## Measured results

Items drawn by the computer, so that their true shape is known; 40 photos each, no graphics card, on an Intel i5-11400H limited to 2 threads.
*True* is the share of the surface within 2 % of the item's size.

| Item | Quality | True | Time | Memory |
|---|---|---|---|---|
| Bowl of curry | Normal | 99.6 % | 3 min 54 s | 1.0 GB |
| Plate with dinner | Normal | 93.6 % | 3 min 45 s | 1.0 GB |
| Steel tray with bowls and cups | Normal | 91.9 % | 3 min 20 s | 0.9 GB |
| Bowl of curry | Draft | 99.6 % | 2 min 41 s | 0.8 GB |
| Bowl of curry, with a graphics card (RTX 3050) and all cores | Normal | 99.7 % | 1 min 40 s | 2.2 GB |

Real photos are harder than drawn ones. The goals, all results and a list of every mistake found so far: [docs/targets.md](docs/targets.md).

## Known limits

- **Imported photos** carry no tilt data. Photos from steeply above are then harder to join to the side views; a whole group can be left out,
  thin walls can get a hole, and the check can still say *good*. Look at *Photos used*, and turn the model round once.
- What no photo shows is guessed. The inside of a deep, plain, empty mug is only an estimate.
- See-through items (glass, clear plastic) are not supported. Shiny ones give the right outer shape with a rougher surface.
- The item must not move between two photos.

All of them, with what helps: [Troubleshooting and known limits](docs/troubleshooting.md).

## Project layout

```
src/            the program: window (app.py), command line (main.py), engine; C++ in src/core
tests/          automatic tests (pytest)
benchmarks/     how true, fast and small are the models: slow measurements, not tests
examples/       ready-to-run scripts
docs/           guides
tools/          make the AI model files from the published weights
installer/      packaging: PyInstaller, Inno Setup for Windows, a .deb for Linux
.github/        CI, release workflow, issue and pull request forms
```

## Documentation

| Document | For |
|---|---|
| [User guide](docs/user-guide.md) | scanning, building, the 3D view, editing in Blender |
| [Command line](docs/command-line.md) | commands, options, exit codes, JSON output |
| [Troubleshooting and known limits](docs/troubleshooting.md) | when something goes wrong |
| [Where the files are](docs/data-storage.md) | scan folders, file formats, settings |
| [Examples](examples/README.md) | trying it out, driving it from another program |
| [Architecture](ARCHITECTURE.md) | modules, data flow, design decisions |
| [Contributing](CONTRIBUTING.md) | development set-up, rules, tests |
| [Targets and results](docs/targets.md) | what a good build is, and what was measured |
| [Releasing](docs/releasing.md) | how a version is made |
| [Changelog](CHANGELOG.md) | what changed |

## Privacy and security

- No account and no telemetry. Scans, settings and logs stay on your PC.
- The only automatic request the app knows is a look for a new version, at most once a day. It sends no personal data, can be switched off in Settings, and an
  update is installed only when its checksum and signature are right. It stays off until the project has published releases.
- Add-ons are downloaded only when you click Install, and only if they match the fingerprint built into the app.
- The phone link works in your own network only, needs the one-time code in the QR code, and accepts one phone.
- **Help → Report a problem** saves a zip with logs and reports: no photos, user name and paths removed. Nothing is sent by itself.

Found a security problem? Please follow [SECURITY.md](SECURITY.md).

## Contributing

Bug reports, scans that went wrong and pull requests are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md); everyone is expected to follow the
[code of conduct](CODE_OF_CONDUCT.md).

## Licence

[MIT](LICENSE). The libraries and AI models it uses have their own licences, listed in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt). The two AI
models are SAM 2.1 (Meta) and Depth Anything 3 Small (ByteDance), both Apache-2.0.
