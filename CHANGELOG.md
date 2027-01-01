# Changelog

## 1.0.1 — 2027-01-01

- **The 3D view shows the model in the installed app too.** The installers of 1.0.0 lacked the Qt plugin that reads model files, so the view stayed empty; the models
  themselves were built and exported. The release is now tried with a real model in the window, and the log says when the view cannot load one.
- **No more hole in the wall of a bowl that was measured well.** Where a wall is thin, its two sides can cancel each other out. Such a spot is now closed wherever photos
  measured a surface. It was missed when the far side of the bowl showed through it. Whether a hole stayed hung on tiny differences between the outlines: the same scan
  had one when built on the processor, and none with the graphics card.

## 1.0.0 — 2026-12-31

- **Installers for Windows and for Ubuntu and Debian** on the release page.
- **Works on Linux** (64-bit Intel or AMD). The installation from source failed there, because one package exists for Windows only.
  *Use graphics card* is greyed out on Linux, since it needs DirectX, and the PC check gives the firewall hint that fits the system.
- **The project folder has a new order.** The program is in `src/`, slow measurements in `benchmarks/`, guides in `docs/`, sample scripts in `examples/`, and all
  packaging in `installer/`. From source the app now starts with `python src/app.py`, the command line with `python src/main.py`. Scans, settings and models are
  not affected. **Help → User guide** opens the guide in `docs/`.
- New documents: a longer README, ARCHITECTURE, CONTRIBUTING, SECURITY, a code of conduct, guides for the command line, file formats, troubleshooting and releases, and a
  description at every function in `src/`.
- **"Use graphics card" does what it says.** Ticked: all AI models run on the graphics card, on a laptop on its own card and no longer on the weak graphics
  inside the processor, and the rest of the build uses all cores the power setting allows. Not ticked (now the default): the card is not touched, and a build
  takes two cores at most. If the card fails, the processor carries on and the report says so.
- **Filled dishes come first**: bowls, plates and trays with food get smooth, closed outsides. Small holes in walls are closed, unless photos
  look through them, and lumps are evened out where the shape was only guessed; what was measured stays as it is.
- One box drawn on an imported video is enough: the item is followed from photo to photo, also when the photos are far apart. A plate is cut
  out with its rim, not only the food on it.
- Dark and plain photos keep their weak points, so more photos find their place (a red plate: 80 of 80, it was 41), and a video filmed sideways gives as many photos as an upright one.
- **The table is found also when it is plain.** Until now this took sharp points on it, which most kitchen tables don't have. Now the photos are laid
  onto a guessed table until they show the same picture there; stains, grain and shadows are enough. The item stands upright, ends where the
  table begins, and shadows or a cloth under it stay out. Where no table can be found (a cloth with deep folds), the foot is estimated.
- A napkin or a sheet of paper under a dish is no longer built as a part of it: what is measured to lie flat on the table is left out, up to where its colour ends.
- A large item with photos from one side only no longer gets the walls of the room built into it: when the outlines grow far beyond the first ones, the first ones stay.
- A PC with 4 GB of memory is no longer warned away from Normal, and may use High: the limits now come from measured builds (Draft 0.8, Normal 1.1, High 1.4 GB). A long video gives at most 100 photos, spread evenly.
- Food is no longer taken for the table, and a thin plate no longer gets a hole where it is cut flat.
- The space under a bowl's belly stays empty: only photos that can see a spot decide what is there.
- Bowls, cups and plates narrow towards their foot all the way round, also where photos from low down exist on one side only.
- A bowl full of food keeps its rim: following one drawn box from photo to photo, the outline used to shrink to the food.
- Sides that no photo shows get a smooth colour from what is around them, no longer hard patches.
- The app says when photos from low down are missing: without them the lower outside of a bowl is only estimated.
- No table colour on the item: colour is taken only from inside its outline.
- Small PCs (two cores, 4 GB) get Normal quality on both cores by default. They used to get Draft on one core that rested half of the time.
- The AI files are 94 MB instead of 250 and work faster.
- **A new engine for the shape, made for PCs without a graphics card.** It measures the distance of every spot on the item by comparing the
  photos with each other (written in C++, on the processor), and joins what several photos agree on. Hollow items come out hollow:
  before, a real patterned bowl built without a graphics card was a closed lump. On items of known shape 97 to 100 % of
  the surface is now within 2 % of the item's size (a bowl, a box, a printed and a plain vase). The inside of a deep plain mug is still
  only an estimate (67 %), and the app says so.
- The same photos give the same shape with and without a graphics card. The OpenCL add-on is gone.
- Less memory: a hard case (plain mug, 40 photos, Normal) needs 1.1 GB instead of 1.5. The photos are kept compressed while they
  are not looked at, and the graphics drivers are no longer loaded for nothing.
- The AI models need half the memory for the same answers: 0.4 GB instead of 1.0 to cut out, 0.5 instead of 0.6 for the form.
- Which of the AI's answers is right is decided by the points matched on the item. Where none is, the AI is asked again with some
  points on the item and some beside it. Outlines the AI made itself count; those worked out from the other photos only say where to look.
- The AI looks at 30 photos spread round the item; the shape says where the item is in the rest.
- What lies under the item is no longer added to its outline where it reaches past the phone's white frame.
- Thin walls of plain items stay closed. Their inside is only guessed, and a guess behind the outside used to leave holes, or no base at all.
  Now no guess lies behind the item's far side, and where a photo shows the item, the model is solid.
- The outlines hold the AI model's form of a plain item in place; what was measured fine-tunes it only where the two agree. A few wrong
  distances used to pull a whole side in.
- A model is not called **Good** when more than half of the item is too plain to be checked.
- Plain, shiny, thin and large items get their real shape. A second AI model (Depth Anything 3 Small, 48 MB) knows what
  things look like where the photos show no detail to compare. It first finds what stands on the table, so the cut-out AI is told
  exactly what to cut out, then it gives the form; real texture still gives the fine detail. A
  headphones' band and a mouse's cable are open loops, and a backpack comes out without the room behind it.
- Photos from all sides are tied together through the table. The phone's tilt turns each photo into a view straight down on it, where
  photos from far apart still match. Before, one side of an item could hang on the rest by 20 points and end up turned or too small
  (a mug's torn handle, a jar's twisted lid), and photos were left out. The camera step is faster for it.
- An item under a glass dome keeps both: what stands inside, and the glass as a see-through part of its own (in GLB and in the app;
  the other formats hold the solid part).
- Both AI models are used on PCs with little free memory: 0.3 GB for the cut-out, 0.65 GB for the form of plain items. If there is less, the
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
  photos sent anywhere), on the processor. It is told where the item is by the
  solved cameras, and photos that disagree with the others are asked again. In a real scan of a pen holder on a magazine,
  26 of 91 outlines used to be thrown away; now none. The old colour method is the backup (Step settings, "Cutting out").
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

### The first version, before the changes above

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
