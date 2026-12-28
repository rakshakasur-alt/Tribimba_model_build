# Changelog

## Unreleased

- Plain, shiny, see-through, thin and large items get their real shape. A second AI model (Depth Anything 3 Small, 95 MB) knows what
  things look like where the photos show no detail to compare. It first finds what stands on the table, so the cut-out AI is told
  exactly what to cut out, then it gives the form; real texture still gives the fine detail. A clear bottle has its base and cap, a
  headphones' band and a mouse's cable are open loops, and a backpack comes out without the room behind it.
- Photos from all sides are tied together through the table. The phone's tilt turns each photo into a view straight down on it, where
  photos from far apart still match. Before, one side of an item could hang on the rest by 20 points and end up turned or too small
  (a mug's torn handle, a jar's twisted lid), and photos were left out. The camera step is faster for it.
- An item under a glass dome keeps both: what stands inside, and the glass as a see-through part of its own (in GLB and in the app;
  the other formats hold the solid part).
- The model's edges are pulled onto the outlines in the photos. How strictly the outlines carve is now chosen per scan, so the gap
  under a mug's handle stays open, and a cable or stalk too thin for the smoothing is put back.
- Both AI models are used on PCs with little free memory: 0.6 to 0.8 GB with a graphics card, 1.1 GB without. If there is less, the
  report says so and the next build tries again, instead of keeping the rough shape.
- Plain items get their photos: the app used to refuse photos with too little detail on the item and still said "Good".
  In a test with 20 items this left 5 with a single photo and others with gaps of 50° and more.
- The progress ring can always be finished. Before, a part of it could stay empty however often you walked around.
- The phone and the PC say why no photo is taken, and the scan keeps count of the reasons.
- Black items are no longer called too dark in a bright room, plain or shiny items are recognised while you walk on, and
  step 2 accepts items that fill 55 % of the picture (it was 70 %, which refused many photos).
- No more "Move closer", "Move back" in turn. The item may reach over the white frame as long as the whole of it is in the
  picture: going 12 % closer than the last photo used to be refused in nearly half of the photos of step 2. One odd look no
  longer sends anybody back, and with the mat a small item is no longer both too close and too far away.
- Far more photos are used. Photos taken near each other by the phone's compass are now compared closely, also on a plain item
  on a repeating cloth, and photos that fell apart into two groups are joined again when the photos and sensors confirm it. In 18 test scans 1030 of 1077
  photos are used, it was 845.
- The cut-out no longer drops lids or adds the cloth: it uses the box the phone drew round the item, picks among the AI's
  answers the one that fits the other photos and that the AI is sure of, and keeps openings where the table shows through
  (handles, cable loops, a headphones' band). A box that holds only a part of the item in one photo no longer cuts a corner off, and
  neither does the phone's white frame when the item reaches past it.
- A cloth that hangs down round a stool is recognised as the table, so the model ends flat there instead of in rags.
- Without a graphics card the AI cuts out 30 photos spread round the item and the shape gives the outlines of the rest. The
  AI needs less than half of the memory it did. As on a PC with 4 cores and no graphics card, Normal takes 40 % less time
  over 17 scans (2 to 4.5 minutes each) and never more than 1.5 GB of memory, it was up to 3.2 GB.
- Boxes on a table are measured along their sides, not across their corners.
- An honest verdict: a model built from one side only, with more than half of the item missing or much larger than the item in
  the photos, is **Failed**. A missing cable no longer fails a good model; the app says that it is missing.
- After a scan the app checks right away whether the photos fit together and offers **Add photos** while the item still
  stands there. Scans with fewer than 20 photos are not built.
- The app asks what the item is like (normal, plain, shiny, see-through) and says how to prepare it.
- Every model is now checked against the photos and marked **Good**, **Usable** (with the problems and what to do) or
  **Failed**. Some photos are predicted from their neighbours through the finished model; where shape or camera positions
  are wrong, the pictures don't match. A failed build is never announced as "Done" and never replaces an earlier model
  that passed. Models built before this say "Not checked" until they are built again.
- The item is cut out of its background by a small AI model that ships with the app and runs on your PC (no internet, no
  photos sent anywhere): on the graphics card when there is one, else on the processor. It is told where the item is by the
  solved cameras, and photos that disagree with the others are asked again. In a real scan of a pen holder on a magazine,
  26 of 91 outlines used to be thrown away; now none. The old colour method is the backup (Step settings, "Cutting out").
- More accurate size: every model came out about 1 voxel too thick on each side (0.3 to 1 mm), and depths were measured
  up to half a small pixel off. The finished surface is now moved onto the measured depths. A test box of 120 x 80 mm
  measures 1.3 % and 2.4 % too large instead of 3.4 % and 5.4 %.
- The inside of a bowl on a plain table is no longer taken for the table, which cut the bowl's base off.
- Reopening a scan, or reloading the phone's page, no longer ruins it: the phone's compass then counts from a new
  direction, and every photo from before was turned down (63 of 92 in a real scan). The jump is now measured from the photos.
- An item on a surface that sags a little (a magazine on a chair) is separated from it; only flat tables were recognised.
- The points and cameras preview stands on the grid instead of hanging below it (scans without the mat), with smaller
  points and new camera markers: small pyramids that point where each photo was taken.
- Light buttons in the 3D view: Studio, Even and Side, and a brightness control.
- Flash button on the phone page (off by default, shown when the phone's browser can switch its light).
- Camera solving uses exact derivatives and no longer stops before it has finished: about 4x faster, and more accurate.
- Faster builds that need far less memory (three real scans: Normal in about half the time, with about a third less memory
  at the peak or better): each photo is opened once for painting, the texture is unwrapped in pieces, depths are merged
  without temporary copies, cut-outs start from the outline already known, the maths library no longer reserves memory
  for every processor thread, and photos, matches and outlines are let go as soon as no later step needs them.
- Smoother, closed surfaces: measured depths are smoothed together, so noise, printed text and the steps between photos no
  longer show as bumps, and thin walls such as a bowl's no longer have dozens of small holes, at most one or two (they can come out ~1 mm thicker).
- Without the mat, the model is stood upright: its walls, rim and base show which way is up (it used to lean a few degrees,
  which also made its height, and so its size, wrong).
- Straight-sided items line up with the grid, so a box is measured along its sides, not across its corners.
- A plain lid or side is no longer sliced off where few points were matched.
- Cleaner textures: no dark specks along edges, lettering at High is no longer broken up by spots wrongly taken for
  hidden, and the colour no longer jumps from photo to photo on small bumps.
- A build that runs out of memory says so in plain words.
- Cleaner cut-outs: every photo is cut out alone, then twice more with the rough shape that the photos agree on, so a bag
  or door behind the item no longer ends up in the model. An outline that still doesn't fit the others is left out.
- Far fewer lost photos: matching no longer drops good photo pairs because of an OpenCV fault, a photo at the edge of a
  gap can be placed from fewer points if all its matches agree, photos from above get a second matching attempt, and
  photos that were turned down early are tried again. Every placed photo is checked against the phone's sensors.
- Without the mat, the model ends flat at the lowest surface the photos saw. Before, a cone under the item counted as
  height, so a typed height made the item too narrow. **Models built before this can have a wrong width and depth:
  build them again.**
- Existing scans are rebuilt from scratch once, because the results change.
- Capture step 3 also takes 6 photos from halfway up, which link the photos from the side to the ones from above.
- Fixed: the "Real size" button crashed when it was clicked.
- Window laid out like Meshroom: Projects | Images | 3D view, with the build, its stages and the size/warnings in a
  strip underneath. The 3D view follows a build live: points and cameras after step 4, the shape after step 6,
  the textured model after step 7. The Images panel marks photos the build could not use.
- No more holes from the flat bottom: the shape is cut at the floor before meshing instead of squashing the part below
  onto it (that folded the bottom into broken edges). Finer meshes: 30k / 80k / 160k triangles (Draft / Normal / High).
- Each step keeps its result for the last 3 settings combinations, so switching Quality (or a step setting) back
  reuses the finished steps instead of starting again. Step 1 shows "cached" too.
- `out/` holds only the ticked formats and `report.json`: a build removes older exports of unticked formats there
  (re-export any time) and keeps `sparse.ply`, `cameras.json` and `shape.obj` in `cache/`.
- Blender round trip: ✎ → Edit the shape in Blender copies the shape to `out/shape.obj` only when asked, so a build
  never overwrites an edit; File → Import → Edited shape from Blender… textures it.
- Set the real size on any built model (height, longest side, width or depth), also over the mat's size; Clear goes back.
- View → Dark mode; warnings are readable in dark mode.

## 1.0.0 — first release (unreleased)

- Guided 3-step capture from a phone (QR pairing, browser page, main rear camera only) or a webcam, with live
  guidance: item lost, cut off, distance, centre, speed, sharpness, light, texture, keep the mat in view.
- Import photos, a folder or a video; drag and drop; HEIC via the HEIC add-on.
- Printable ChArUco scale mat (single sheet or numbered tiles) for real size, floor and front direction.
- Camera calibration with the same mat.
- Own reconstruction engine: incremental structure from motion with bundle adjustment, outline carving refined by
  photo-consistency, flat coloured bottom, vertex colours and a baked photo texture.
- Export PLY, GLB, OBJ, STL, 3MF, and USDZ (add-on); re-export without rebuilding; Export to any folder.
- Step by step: run the build up to any step, change each step's settings (key + Advanced), edit the masks or the
  shape (Blender round trip via out/shape.obj) and texture the edited shape; Reset to defaults; Clear cache.
- Desktop app: 3D preview, size panel, build progress with cancel/resume, power modes, CPU/RAM status bar,
  PC check, add-ons, settings, verified updates, problem reports without photos.
- Optional graphics-card help ("Use graphics card (GPU)" / `--gpu`, GPU add-on via OpenCL) for shape refining and
  painting, with automatic fallback to the processor. Faster carving for everyone (plane sweep, ~40x).
