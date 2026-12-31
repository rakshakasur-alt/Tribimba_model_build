# Command line

Everything the window does is also a command. Run them from the project folder, with the virtual environment active.

```
python src/main.py check                                   # is this PC good enough, and which settings suit it
python src/main.py mat --paper A4 [--margin 8]             # printable mat (A4, Letter, A3, A1 or 500x500)
python src/main.py calibrate --source phone --name pixel7  # or: calibrate <folder of mat photos> --name cam
python src/main.py capture --source phone --name mug       # guided capture (or --source webcam)
python src/main.py import <photos | folder | video>        # make a scan without building it
python src/main.py build <scan folder | photos | folder | video> --quality normal --power balanced --formats glb,stl
python src/main.py export <scan folder> --formats usdz,3mf --to D:\Models
python src/main.py addon list | install usdz|heic | remove usdz
```

Add `--help` to any command for all of its options.

## Build options

| Option | Meaning |
|---|---|
| `--quality draft\|normal\|high` | Photo size, detail and texture size, see the table below. Default: `normal` |
| `--power full\|balanced\|cool` | How hard the PC works. `cool` is for thin laptops and battery. Default: `balanced` |
| `--gpu`, `--no-gpu` | AI models on the graphics card, the rest on all cores `--power` allows. Default: off, two cores at most. The card itself is used on Windows only |
| `--formats ply,glb,obj,usdz,stl,3mf` | What to write, or `all`. USDZ needs its add-on |
| `-o FOLDER` | Write the files there, named after the scan, instead of into the scan's `out/` |
| `--known height=120mm` | Real size when there is no mat; also `longest=15cm`, or inches |
| `--square-mm 49.6` | Real size of a mat square when the print came out smaller or larger |
| `--until 5` | Stop after this step (1 to 8), to look at its result or change it |
| `--params '{"voxels": 300}'` | Change settings of single steps; all of them are listed in [`src/params.py`](../src/params.py) |
| `--mesh smoothed.obj` | Texture a shape edited in Blender. `--original-shape` goes back |
| `--box x,y,w,h`, `--no-box` | Where the item is on the first photo, in pixels. Without the mat it is needed; the command asks for it when you don't give it. `--no-box`: don't ask |
| `--force` | Build even when memory or disk look too small |
| `--scans-dir FOLDER` | Where new scans are made. Default: `Documents/Photogrammetry Scans` |

| Quality | Photos shrunk to | Grid | Triangles, at most | Texture | Free memory wanted |
|---|---|---|---|---|---|
| draft | 960 px | 128 | 30,000 | 1024 px | 0.9 GB |
| normal | 1280 px | 256 | 80,000 | 2048 px | 1.1 GB |
| high | 1600 px | 384 | 160,000 | 4096 px | 1.6 GB |

With `--gpu`, 1 GB more.

Ctrl+C stops a build at any time. Finished steps are kept, and the same command goes on from there.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Done. Whether the model is any good stands in `report.json` under `verdict` |
| 1 | Unexpected error; details are in the log |
| 2 | Something you can put right: the message says what |
| 130 | Stopped with Ctrl+C |

## Driving it from another program

`--progress-json` prints one JSON object per line instead of a progress bar. The desktop app uses exactly this.

```json
{"stage": 3, "of": 8, "name": "Matching photos", "pct": 42, "note": ""}
```

| `event` | When | Fields |
|---|---|---|
| (none) | progress | `stage`, `of`, `name`, `pct`, `note` (`"cached"`: the step was already done) |
| `imported` | photos were copied into a new scan | `scan`, `kept`, `rejected` |
| `warning` | something to tell the user | `text` |
| `preview` | a step has something to show in 3D | `path` |
| `stopped` | stopped early with `--until` | `step` |
| `done` | the build is finished | `report`, `files`, `preview` |
| `exported` | `export` is finished | `files` |
| `error` | failed, followed by exit code 1 or 2 | `message` |

A working example is [`examples/build_many.py`](../examples/build_many.py).
