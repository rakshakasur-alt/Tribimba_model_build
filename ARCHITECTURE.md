# Architecture

How the program is put together, for people who want to change it. For using it, see the [README](README.md).

- [The big picture](#the-big-picture)
- [Folders](#folders)
- [Modules](#modules)
- [The build, step by step](#the-build-step-by-step)
- [Data flow and cache](#data-flow-and-cache)
- [Live capture](#live-capture)
- [Conventions](#conventions)
- [Design decisions](#design-decisions)
- [Where to change what](#where-to-change-what)

## The big picture

The window never does heavy work. Every import, build and export is a child process that runs the command line and reports in JSON lines. If one
of them crashes, or runs out of memory, the window and the scans are unharmed.

```mermaid
flowchart LR
    phone["Phone browser"] -- "HTTPS, own network only" --> app
    app["app.py<br/>window"] -- "starts" --> main["main.py<br/>command line, build"]
    main -- "JSON lines" --> app
    main --> engine["engine<br/>sfm, cutout, depth, ground, stereo, mesh"]
    engine --> core["src/core<br/>C++ library"]
    engine --> models["src/models<br/>AI files (ONNX)"]
    main <--> scan[("scan folder<br/>photos, cache, out")]
    app <--> scan
```

## Folders

| Folder | Contents |
|---|---|
| `src/` | The program. Its modules import each other by plain name (`import mesh`), so they stay together in this one folder |
| `src/core/` | C++ source; the compiled `core_v2` and `core_v3` libraries land next to it and are not in Git |
| `src/models/` | AI model files; downloaded by `python src/cutout.py`, not in Git |
| `tests/` | pytest suite. Runs without the AI models, with settings and add-ons kept away from yours |
| `benchmarks/` | `truth.py` builds items of known shape and measures the error; `score_scans.py` compares builds of real scans |
| `examples/` | Scripts for trying it out and for driving it from other programs |
| `docs/` | Guides |
| `tools/` | Make the AI model files from the published weights |
| `installer/` | `photogrammetry.spec` (PyInstaller), `setup.iss` (Windows installer), `deb.sh` (Linux package), `check_build.py` (does the installed app build a good model) |

## Modules

**Window and command line**

| Module | Job |
|---|---|
| `app.py`, `viewer.qml` | The desktop window (PySide6) and its 3D view. `Job` runs a child process, `MainWindow` is the rest |
| `main.py` | Commands and the build: runs the steps, keeps the cache, writes the report |
| `params.py` | Every setting of every step, with defaults, limits and explanations, in one table |
| `power.py` | Threads, cores, priority and rest breaks, set before numpy loads |
| `syscheck.py` | Is this PC good enough, and which settings suit it |
| `addons.py`, `updater.py` | Optional packages and new versions: downloaded only when verified |
| `util.py` | Safe file writes, logging, progress, the `UserError` with a plain-language fix |

**Getting photos**

| Module | Job |
|---|---|
| `phone.py`, `phone.html` | A small HTTPS server and the page the phone opens |
| `capture.py` | The guided scan: when to take a photo, what to tell the user |
| `track.py` | The rules behind it: is the item in the frame, sharp, bright enough |
| `calibrate.py` | Camera profiles |
| `mat.py` | The printed mat: PDF, detection, scale and floor |
| `ingest.py` | Scan folders; import of photos and videos |

**Engine**

| Module | Step | Job |
|---|---|---|
| `sfm.py` | 2 to 4 | Features, matches, cameras and points (structure from motion) |
| `cutout.py` | 5 | The item's outline in every photo (SAM 2.1); `Net` runs a model file on the processor or the card |
| `ground.py` | 5 | Where the table is, also a plain one |
| `depth.py` | 5, 6 | Rough depths of plain items (Depth Anything 3) |
| `stereo.py`, `core/shape.cpp` | 6 | The shape: distances measured between photos, joined in a grid |
| `mesh.py`, `core/paint.cpp` | 5 to 7 | Region, outlines by colour, triangles, texture |
| `quality.py` | 7 | Is the finished model any good? |
| `export.py` | 8 | GLB, OBJ, PLY, STL, 3MF, USDZ |
| `native.py` | | Compiles and loads the C++ library |

## The build, step by step

`main.build()` is the conductor. The names of the steps are in `util.STAGES`.

```mermaid
flowchart TD
    A["1 Loading photos"] --> B["2 Finding features"] --> C["3 Matching photos"] --> D["4 Solving cameras"]
    D --> E["5 Cutting out the item<br/>AI outlines, or by colour; find the table"]
    E --> F["6 Carving the shape<br/>measure distances, join, close, smooth, triangles"]
    F --> G["7 Painting colours<br/>texture, then the check"]
    G --> H["8 Saving files"]
    D -. "photos that fit no other are reported" .-> R["report.json"]
    G -. "verdict" .-> R
```

1. **Loading photos.** `ingest.load_frames` shrinks them and keeps them packed in memory (`Photos`). `mat.detect` looks for the mat.
2. **Finding features.** SIFT points. A plain photo keeps its weak ones too.
3. **Matching photos.** `sfm` compares photos that may overlap: by compass direction in a phone scan, by looks in imported ones. A match counts
   only when it fits one camera motion.
4. **Solving cameras.** `sfm.Reconstruction` starts with a good pair, adds photo by photo and adjusts everything together. Parts that don't connect
   are solved on their own and joined to the largest one where possible. Then the mat, or the table, gives "up" and the scale.
5. **Cutting out the item.** The solved points tell the AI where the item is. It looks at 30 photos; the shape these agree on tells the rest where to
   look. Without the model files, or when colours do better, `mesh.make_masks` cuts out by colour. `ground.find` finds the table.
6. **Carving the shape.** `stereo.measure` finds, for each pixel, the distance at which neighbouring photos show the same thing. Only what several photos
   confirm counts. `stereo.solid` joins it: solid behind a surface, air where photos look through. Plain items get their rough form from `depth.form`.
7. **Painting colours.** `mesh.bake_texture` takes each spot's colour from the photos that see it best. `quality.photo_fit` then predicts photos from other
   photos through the model; a wrong shape shifts the picture.
8. **Saving files.** `export.export`, for each ticked format.

## Data flow and cache

Each step stores its result in the scan's `cache/` folder, under a key made of all it depends on: photos, camera, box, the settings of this step and of
the ones before it, and a version number of the method.

```
photos + settings ─► key ─► same key in cache/ ? ──yes──► load it (seconds)
                                     └──no──► run the step ─► save it with its key
```

- A changed setting of step 6 reruns steps 6 to 8 only. A stopped build goes on where it was.
- **Change what a step produces, and you must raise its version number** in `main.py`: `MESH_ALGO` for steps 6 and 7, `ALGO` for all before them. Otherwise
  old results are taken for new ones.
- `.npz` files are read with `allow_pickle=False`: a scan folder from someone else can't run code.
- Files are written next to their target and then renamed (`util.atomic_write_bytes`).

File formats: [docs/data-storage.md](docs/data-storage.md).

## Live capture

```mermaid
sequenceDiagram
    participant P as Phone (phone.html)
    participant S as phone.py
    participant C as capture.py
    P->>S: GET / with the one-time code
    loop several times a second
        P->>S: POST /frame (JPEG, compass, tilt)
        S->>C: process(frame)
        C-->>S: message, colour, ring, box
        S-->>P: JSON to draw on the screen
        Note over C: sharp, new view, item in frame: save the photo
    end
```

Frames are checked in memory and thrown away; only the photos that were taken are saved. The phone's compass and tilt are saved with each photo and help
step 3 and 4. Imported photos don't have them.

## Conventions

- **Cameras:** `x_cam = R @ X + t`, pixels = `K @ x_cam`. Photos are BGR arrays, as OpenCV reads them.
- **World:** Z is up, the table is Z = 0, sizes in mm once the scale is known.
- **Masks:** 255 = item, 0 = background, 200 = "expected here, but not seen by the AI".
- **Threads:** the C++ code starts none. Python runs one photo or layer per thread, as many as `power.py` allows.
- **Errors:** raise `UserError` with what the user can do. Everything else is a bug and gets a stack trace in the log.
- **Randomness:** always seeded. The same photos give the same model.

## Design decisions

| Decision | Reason |
|---|---|
| Heavy work in child processes | A crash or a full memory can't take the window down; the power settings apply before numpy loads |
| Own structure from motion | Uses the phone's sensors, the mat and the item's box; no large program to ship |
| Distances measured, AI only for the form of plain items | A guess looks good and is wrong by a few percent; a measurement can be confirmed by other photos |
| C++ on the processor instead of graphics card code | The target PC has no card, and one engine gives one result |
| Two builds of the C++ code (`v2`, `v3`) | Old processors have no AVX2; new ones are faster with it |
| 8-bit AI models | 94 MB instead of 250, and half the memory |
| Every model is checked against its photos | A model can look finished and be wrong; the user must be told |
| Two cores at most without the graphics card | It is made for two, and leaves the rest of a bigger PC free |

## Where to change what

| You want to | Look at |
|---|---|
| add a build setting | `params.PARAMS`, then use it in `main.build`; window and `--params` pick it up |
| add an export format | `export.FORMATS` and the writer in `export.export` |
| add a command | `main.parser` and a `cmd_...` function |
| change what the phone shows | `phone.html`; the messages come from `track.TEXT` and `capture._state` |
| change when a model is called good | the limits at the top of `quality.py`; measure with `benchmarks/score_scans.py` |
| add an add-on | `addons.MANIFEST`: address, SHA-256 and size of each package |
