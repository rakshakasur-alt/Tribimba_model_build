# User guide

How to scan an item and get a measured 3D model. New here? Read [Quick start](#quick-start) and skip the rest until you need it.

- [Quick start](#quick-start): print the mat, scan, build
- [Phone link](#phone-link)
- [Outputs](#outputs): formats, the 3D view, what lands where
- [Step by step](#step-by-step): look at and change what each build step made, edit the shape in Blender
- [Graphics card](#graphics-card)
- More: [command line](command-line.md) · [troubleshooting and known limits](troubleshooting.md) · [where the files are](data-storage.md)

## Quick start

1. **Print the mat** — File → Print mat (or `python src/main.py mat --paper A4`). Print at **100 % / Actual size**,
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
theme (otherwise it follows the system).

**No mat?** Tick **I don't have the mat** in New scan (it's remembered). Put the item on a table with some
pattern (a patterned tablecloth, wood grain, a newspaper): the app finds the table and gives the model a flat
bottom. After the build it asks for one measurement, the **height** or the **longest side** (mm, cm or inch), and
resizes the model in seconds without rebuilding. Command line: `--known height=12cm` or `--known longest=15cm`.
**Set the real size…** (under the size) does the same for any built model, also one scanned on the mat (the typed size
then wins over the mat's; **Clear the typed size** goes back). Width and depth follow the red (X) and green (Y) axes of
the 3D view.
Sizes are less exact than with the mat. A plain table is found too, by its stains, grain and shadows.
On a cloth with deep folds the item's foot is only estimated: smooth it out.

You can also import photos, a folder or a video (Import menu, or drag and drop onto the window).

## Phone link

- Phone and PC must be on the **same Wi-Fi** (or the PC on the phone's hotspot).
- The page uses HTTPS with a certificate made on your PC, so the phone shows a one-time "not secure" warning:
  choose *Advanced → Proceed*. The camera only works on HTTPS pages.
- Windows asks once whether to allow the app on the network: choose **Allow on private networks**. On Linux with a firewall: `sudo ufw allow 8443/tcp`.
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

## Graphics card

**Use graphics card (GPU)** (Windows only; tick box next to Power, off by default; `--gpu` on the command line). Not ticked: the build does not touch the
graphics card and takes two cores at most. Ticked: the AI models run on the graphics card (DirectX 12; on a laptop with two, the faster one), the
rest of the build on all cores the power setting allows. That is quicker and needs about 1 GB more memory; the model is just as good. Graphics built into
the processor (most Intel ones) are slower than the processor itself: tick the box only on a PC with a card of its own. If the card fails, the
processor carries on and the report says so.
