# Photogrammetry

Turn photos, a video or a live phone camera into a **measured, textured 3D model** — on a normal PC with no graphics
card. Everything runs on your computer; nothing is uploaded.

## What you need

|             | Minimum                      | Recommended |
|-------------|------------------------------|-------------|
| CPU         | 2 cores                      | 4 cores     |
| RAM         | 4 GB                         | 8 GB        |
| Free disk   | 2 GB                         | 5 GB        |
| Graphics    | integrated, DirectX 11 / OpenGL 3.3 (for the 3D preview only) | |
| Screen      | 1366 × 768                   |             |
| System      | Windows 10/11 64-bit, or Linux (from source) | |

A phone is optional (any recent Android or iPhone browser). Run **Tools → Check my PC** to see how your PC does.

## Install

**Windows users:** run `PhotogrammetrySetup-<version>.exe`. No admin rights needed (installs for you only, unless
you choose "all users"). A brand-new publisher can trigger a SmartScreen notice even when the installer is signed;
check that the publisher name is right, then choose *More info → Run anyway*.

**From source (developers, Windows or Linux):**

```
python -m venv .venv
.venv\Scripts\activate            (Linux: source .venv/bin/activate)
pip install -r requirements.txt
python cutout.py    # downloads the AI models once: cut-out (155 MB) and depth (95 MB)
python main.py check
python app.py
```

## Quick start

1. **Print the mat** — File → Print mat (or `python main.py mat --paper A4`). Print at **100 % / Actual size**,
   cut along the dashed lines, tape the tiles in number order, keep it flat. Measure the 100 mm bar; if it isn't
   100 mm, type what it measures in the Print mat window.
2. **Scan** — put the item in the middle of the mat, click **+ New scan** and scan the QR code with your phone.
   The phone shows its camera view with a round record button at the bottom (tap to pause / resume).
   - Say what the item is like: **Normal**, **Plain**, **Shiny** or **See-through**. The app then tells you how to prepare
     it and what to expect.
   - **First time with this camera:** it calibrates itself on the same connection. Point the phone at the mat and
     move slowly around it, higher and lower; 15 photos are taken automatically and it switches to scanning by
     itself (the item can stay on the mat; **Skip** = sizes are estimated). Under 1 px accuracy is good.
     Tools → Calibrate does the same on its own.
   - Then keep the item inside the **white frame** on the screen. The frame never moves: the app recognises the item
     in it at the first shot (no tapping), the frame turns green whenever that same item sits inside it, and a photo
     is taken each time you have moved on a little and the picture is sharp. Follow the three steps on the phone:
     1. phone **upright (portrait)**: walk around at arm's length (50–70 cm),
     2. phone **sideways (landscape)**: go around again closer (the item nearly fills the white frame; a bit over it is fine as
        long as the whole item stays in the picture),
     3. phone **sideways**: go around from halfway up (6 photos that link the two heights), then from above, and take one
        shot straight down.
     The screen can stay upright (rotation lock on is fine): the page turns the picture itself from the phone's
     tilt sensor.
   - One slow round per step is enough. When no photo is taken, the phone and the PC say why.
   - **Leave the item where it is after Finish**: the app checks right away whether the photos fit together and whether a
     side is missing. If so, **Add photos** opens the scan again, and the grey parts of the ring show where to stand. The
     build goes on from this check, so it costs no extra time. A scan with fewer than 20 photos can't be built.
3. **Build** — pick quality and power, press **Build**. The ticked formats are exported automatically.

The window has three panels, like Meshroom: **Projects** (your scans), **Images** (the selected scan's photos; ✗ marks
the ones the last build could not use, double-click opens one) and the **3D view**, which follows a build live: the
points and cameras after step 4, the shape after step 6, the textured model after step 7. Quality, power, Build, the
export formats, the build stages and the size/warnings are in the strip underneath. **View → Dark mode** switches the
theme (otherwise it follows Windows).

**No mat?** Tick **I don't have the mat** in New scan (it's remembered). Put the item on a table with some
pattern (a patterned tablecloth, wood grain, a newspaper): the app finds the table and gives the model a flat
bottom. After the build it asks for one measurement, the **height** or the **longest side** (mm, cm or inch), and
resizes the model in seconds without rebuilding. Command line: `--known height=12cm` or `--known longest=15cm`.
**Set the real size…** (under the size) does the same for any built model, also one scanned on the mat (the typed size
then wins over the mat's; **Clear the typed size** goes back). Width and depth follow the red (X) and green (Y) axes of
the 3D view.
Sizes are less exact than with the mat. On a plain table the bottom is cut flat at the lowest spot the photos saw.

You can also import photos, a folder or a video (Import menu, or drag and drop onto the window).

## Phone link

- Phone and PC must be on the **same Wi-Fi** (or the PC on the phone's hotspot).
- The page uses HTTPS with a certificate made on your PC, so the phone shows a one-time "not secure" warning:
  choose *Advanced → Proceed*. The camera only works on HTTPS pages.
- Windows asks once whether to allow the app on the network: choose **Allow on private networks**.
- The app always uses the phone's **main** rear camera (not ultra-wide or telephoto). If the guess is wrong, pick
  the camera on the phone page.
- Live video is checked in memory and thrown away; only the auto-saved keyframes are kept.
- **Flash** (shown when the phone's browser can switch its light; usually Chrome on Android) keeps the light on while you
  scan. Leave it off for shiny items: a light that moves with the phone makes moving bright spots, which spoil the shape.

## Outputs

| Format | Colour | Units / up | Use |
|---|---|---|---|
| PLY  | vertex colours | mm, Z up | MeshLab, CloudCompare, Blender (import scale 0.001) |
| GLB  | texture | metres, Y up | web viewers, Android, Blender, Godot, Unity |
| OBJ  | texture (`.mtl` + `_texture.png`) | mm, Y up | almost every 3D app |
| USDZ | texture | metres, Y up | iPhone/iPad/Mac Quick Look and AR (add-on) |
| STL  | none | mm, Z up | 3D printing |
| 3MF  | shape | mm, Z up | modern slicers |

**After a build** the bottom strip lists every build stage with its own progress bar and the time it took.
The 3D view works like Blender's: drag = orbit, right-drag (or Shift + middle-drag) = pan, wheel = zoom,
double-click = reset; the buttons or the keys **1 / 3 / 7** show the front / right / top (with Ctrl: back / left /
bottom), **Home** fits the model, **Z** switches Textured / Solid / Wireframe. The axis gizmo (top right) shows X
(width), Y (depth) and Z (height); click an axis to look from that side. The grid label gives the square size.
**Studio / Even / Side** change the light: Studio for a general look, Even to judge the colours, Side to see bumps and
dents. **−** and **+** make it darker or brighter.

A build writes **only the ticked formats** to the scan's `out/` folder, plus `out/report.json` (size, detail, scale
source, accuracy, warnings, time per stage); exports of formats you untick are removed there (re-export any time
without rebuilding). The helper files stay in `cache/`: `sparse.ply` (points and cameras), `cameras.json` and
`shape.obj`; the scan folder also has `build.log`.

## Step by step

The build has 8 steps (listed on the right while it runs). You can stop after any step, look at its result, change
it, and go on:

- **▶** on a step runs the build up to that step and stops there. Earlier steps come from the cache in seconds.
  Each step keeps its result for the last 3 combinations of Quality and step settings, so switching Quality back
  (Normal → High → Normal) reuses the finished steps. A Quality you have not built yet runs every step: the photo size
  changes.
- **⚙** opens that step's settings (also Tools → Step settings…). The key settings are shown first, and the rest are
  under **Advanced ▾**. Changed values are bold. Hover a setting to see what it does and its default. A change reruns
  that step and the ones after it.
- **✎** offers what you can change by hand: the point cloud (step 4, `cache/sparse.ply`), the masks (step 5: paint white = item,
  black = background in any image editor, then ▶ step 6), and the shape (step 6, below).
- **Tools → Reset to defaults…** puts every build setting (step settings, quality, power, GPU, export formats) back
  to the stock values. Scans, folders, camera profiles and the mat size are kept.
- **Clear cache** (next to Build, or Scan → Clear cache…) sends a scan's finished steps, masks and edited shape to the
  Recycle Bin, so its next build starts from scratch. Photos and exports are kept.

### Edit the shape in Blender, then texture it

1. **▶** step 6, then **✎ → Edit the shape in Blender**. This copies the shape to `out/shape.obj` (solid, in mm, Y
   up) and opens it. A build never writes `out/shape.obj`, so your edit there is safe; if one exists, you choose to
   open it or replace it (the old one goes to the Recycle Bin).
2. In Blender: File → Import → Wavefront (.obj) with the default settings. Smooth, sculpt or fill holes, but
   **don't move, rotate or scale the object** (the photos have to land on the same spot). Expect it to look large in
   Blender: 1 mm is shown as 1 m.
3. File → Export → Wavefront (.obj) with the default settings (Y up, scale 1).
4. **File → Import → Edited shape from Blender…** (or **✎ → Use an edited shape and texture it…**) and pick the
   file. Steps 1–6 come from the cache; the photos are
   painted onto your shape and the formats you ticked are exported. The edit is kept for later builds until
   **✎ → Go back to the original shape** (or Clear cache). A very dense sculpt makes the texturing slow, so decimate
   it to under ~100k triangles first.

## Command line

```
python main.py check                                   # PC check
python main.py mat --paper A4 [--margin 8]             # printable mat (A4, Letter, A3, A1 or 500x500)
python main.py calibrate --source phone --name pixel7  # or: calibrate <folder of mat photos> --name cam
python main.py capture --source phone --name mug       # guided capture (or --source webcam)
python main.py build <scan folder | photos | folder | video> --quality normal --power balanced --formats glb,stl
python main.py build photos/ --known height=120mm      # no mat: give one real size
python main.py build <scan folder> --gpu              # let the graphics card help (GPU add-on)
python main.py build <scan folder> --until 6          # stop after a step (1-8)
python main.py build <scan folder> --params '{"voxels": 300, "ratio": 0.75}'   # step settings (see params.py)
python main.py build <scan folder> --mesh smoothed.obj # texture a shape edited in Blender (--original-shape undoes it)
python main.py export <scan folder> --formats usdz,3mf --to D:\Models
python main.py addon list | install usdz|heic|gpu | remove usdz
```

Quality: `draft` (fast), `normal`, `high` (needs 8 GB RAM). Power: `full`, `balanced` (default), `cool`
(thin laptops, battery). Stop any time with Ctrl+C (or Cancel): finished stages are kept and the next build resumes.

**Use graphics card (GPU)** (tick box next to Power, or `--gpu`): the card does the heaviest per-pixel work (shape
refining, painting colours) through OpenCL, which NVIDIA, AMD and Intel graphics drivers all provide (built-in Intel
graphics too). The first tick offers the GPU add-on (about 1 MB). If the card fails mid-build the processor carries
on, and the report says so. Measured on a 31-photo scan with an RTX 3050 laptop GPU: shape stage 27 s → 13 s,
painting 21 s → 16 s; camera solving, cut-outs and the UV unwrap stay on the processor, so the whole build is about
20% faster, not several times.

## Privacy and security

- No account, no telemetry. Scans, settings and logs stay on your PC.
- The only automatic network request is a once-a-day update check (can be turned off in Settings); it sends no
  personal data. Updates install only if their checksum and code signature are verified.
- Add-ons download only when you click Install, and only if they match the fingerprint built into the app.
- The phone link works on your local network only, needs the one-time code in the QR, accepts one phone per
  session, and stops when capture ends.
- **Help → Report a problem** saves a zip (logs, report, PC check — **no photos**, user name and paths removed)
  for you to send if you choose. Nothing is sent automatically.

## Troubleshooting

| Problem | Fix |
|---|---|
| Phone can't open the page | Same Wi-Fi? Allow the app on private networks in Windows Firewall; port in use → Settings → port |
| "Only N photos could be placed" | Item too plain/shiny/dark: add light, put the mat under it, take photos closer together |
| "More photos are needed" after a scan | Leave the item and the light as they are, press **Add photos** and walk to the grey parts of the ring |
| Checked as **Failed** or **Usable** | The list under the size says what is wrong and what to do. Failed: a side was never photographed, background was built with the item, or the model doesn't match the photos |
| No size in the report | The mat was not seen: keep it in view, or enter a known size |
| Model has a lid / bulges | Plain surfaces can't be refined from colour; add texture (e.g. tape marks) or more photos |
| 3D preview is off | Graphics driver too old: update it, or open the model in Blender/MeshLab |
| Capture guidance seems wrong | Settings → "Save capture diagnostics", scan once: `<scan>/diagnostics/` gets a guidance log and a small picture every 2 s (stays on this PC, deleted with the scan; Report a problem adds the log, never the pictures). CLI: `capture --diagnostics` |

## Known limits

- Hollows (bowls, cups) need photos looking into them and visible texture inside; thin walls can come out ~1 mm too thick.
- What no photo sees is guessed: take photos from above too, or a lid stays rough and can change the measured height.
- Shiny and see-through items give their outer shape, but a rough surface, and their picture is painted on. An item under a glass
  dome gets the glass as a see-through part, in GLB only. Washable matte spray or powder still gives the best result.
- Thin loose parts, such as a mouse's cable, can lack a loop that lies far from the item.
- Big items need photos all round as well: with a gap of a quarter turn, only the photos of one side are used.
- Don't move or turn the item between two photos.
- Phone frames are limited to the browser stream (about 1080p).

## Development

```
pip install -r requirements-dev.txt
ruff check .
python -m pytest            # includes an end-to-end build of a synthetic scan (~5 min)
```

Licence: MIT (see `LICENSE`); third-party licences in `THIRD_PARTY_NOTICES.txt`.
