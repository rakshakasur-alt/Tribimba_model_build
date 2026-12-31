# Where the files are

Everything stays on your PC, in plain files. There is no database.

## A scan

One folder per item, by default in `Documents/Photogrammetry Scans` (change it in Settings, or with `--scans-dir`).

```
Mug/
├─ scan.json        about the scan: name, date, camera, photos that were turned down
├─ frames.json      one entry per photo, in the order they were taken
├─ frames/          the photos: 0001.jpg, 0002.jpg, ...
├─ masks/           one picture per photo, white = item, black = background; you may paint on them
├─ cache/           results of finished steps; safe to delete, the next build makes them again
├─ out/             the model in the formats you ticked, and report.json
├─ build.log
└─ diagnostics/     only with "Save capture diagnostics"
```

Your own photos are copied in, never moved or changed. To back up a scan, copy the folder; `cache/` can be left out.

### scan.json

| Field | Meaning |
|---|---|
| `format_version` | 1. A scan from a newer version of the app is refused, not guessed at |
| `name`, `created` | name and date |
| `source.type` | `phone`, `webcam`, `photos` or `video` |
| `camera` | name, picture size and calibration profile; for imported photos `focal35`, the focal length from the photo |
| `box` | where the item is on the first photo: `{"file", "rect": [x, y, w, h]}` |
| `known` | the real size you typed, such as `height=120mm` |
| `rejected` | photos that were not imported, with the reason |

### frames.json

| Field | Meaning | Phone scan | Imported |
|---|---|---|---|
| `file` | name in `frames/` | ✓ | ✓ |
| `source` | `phone`, or the original file name | ✓ | ✓ |
| `sharpness` | higher is sharper; only comparable within a scan | ✓ | ✓ |
| `order` | place in the row, `null` when not known | ✓ | ✓ |
| `step`, `box` | capture step, and where the item was seen | ✓ | |
| `heading`, `elevation` | where the camera stood, in degrees: around the item, and above level | ✓ | |
| `distance_mm`, `mat` | distance to the item and the mat's corners, when the mat was seen | ✓ | |

Imported photos carry no compass or tilt data, so they have to fit together by their pictures alone.

### out/report.json

| Field | Meaning |
|---|---|
| `size` | `width`, `depth`, `height`, `unit` (`units` instead of `mm` when no real size is known) |
| `scale.source` | `mat`, `known` or `none` |
| `photos` | `used`, `total`, `rejected` with reasons, `groups` (more than 1: some photos could not be joined to the rest) |
| `verdict.status` | `good`, `usable` or `failed` |
| `verdict.problems` | what is wrong and what to do about it |
| `verdict.fit`, `worst` | how well photos match when seen through the model, 0 to 1: on the whole, and on the worst side |
| `verdict.outline`, `hole`, `checked` | match of the outlines; share of holes; share of the surface that could be checked |
| `reprojection_px` | accuracy of the solved cameras; under 1 is good |
| `detail_mm` | smallest detail the grid can hold |
| `triangles`, `texture` | size of the model |
| `cutout`, `shape` | how the item was cut out, and how its shape was found |
| `params` | step settings that differ from the stock ones |
| `times_s`, `total_s` | time per step and altogether |
| `warnings`, `exported` | warnings, and the files that were written |

### cache/

| File | From step | Contents |
|---|---|---|
| `features-*`, `matches-*`, `mat-*`, `sfm-*` `.npz` | 1 to 4 | points in each photo, matches, mat corners, solved cameras |
| `masks.npz` | 5 | where the item is in space, and where the table is |
| `mesh-*.npz`, `shape.obj` | 6 | the shape without colours; `shape.obj` is in mm, Y up |
| `edited.npz` | 6 | a shape brought back from Blender |
| `model.npz` | 7 | the finished model with its texture; exports are made from this |
| `cameras.json`, `sparse.ply` | 7 | for each photo `R`, `t`, `K` (x_cam = R · X + t), and the point cloud |
| `check.json` | 4 | which photos fit together |
| `preview*.glb` | 4, 6, 7 | what the 3D view shows |

Each `.npz` carries a key made of everything its result depends on: photos, settings and the version of the method. If the key no longer
matches, the step runs again. The last 3 combinations of settings are kept. Files are written under another name first and then renamed, so a
crash never leaves half a file.

## The app's own data

| What | Windows | Linux |
|---|---|---|
| Logs, camera profiles, certificate of the phone link | `%APPDATA%\Photogrammetry` | `~/.local/share/Photogrammetry` |
| Add-ons | `%LOCALAPPDATA%\Photogrammetry\addons` | `~/.local/share/Photogrammetry/addons` |
| Settings | Registry: `HKEY_CURRENT_USER\Software\Photogrammetry\Photogrammetry` | `~/.config/Photogrammetry` |
| AI models | `src/models` (from source), inside the app (installed) | `src/models` |

Uninstalling asks before it touches your scans; the recommended answer keeps them.
