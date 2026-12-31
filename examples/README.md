# Examples

Run them from the project folder, after the steps under [Install from source](../README.md#install-from-source).

| Example | What it shows | Needs |
|---|---|---|
| [`demo.py`](demo.py) | The whole way from photos to a 3D model. It draws its own photos of a bowl of curry. | nothing else |
| [`build_many.py`](build_many.py) | Driving the app from another program: many items in one go, live progress, a table of results | one folder of photos per item, taken on the printed mat (or `--box`, see the head of the file) |

```
python examples/demo.py
python examples/build_many.py my-photos my-scans --quality normal --formats glb,stl
```

`demo.py` writes into `demo/` (ignored by Git):

```
demo/curry/
├─ frames/          the 40 drawn photos
├─ frames.json      one entry per photo
├─ scan.json        the scan's own data
├─ masks/           where the item is in each photo
├─ cache/           finished steps, so that the next build is quick
├─ build.log
└─ out/
   ├─ model.glb     the model: open it in any 3D viewer
   ├─ model.obj     the same with model.mtl and model_texture.png
   └─ report.json   size, accuracy, photos used, warnings
```

All files and fields are explained in [docs/data-storage.md](../docs/data-storage.md).

## One-liners

```
python src/main.py build my-photos/mug --known height=95mm          # no mat: draw a box round the item, give one real size
python src/main.py build "scans/mug" --until 5                      # stop after the item is cut out, to look at the masks
python src/main.py build "scans/mug" --params "{\"voxels\": 300}"   # change one setting of one step (Windows quoting)
python src/main.py export "scans/mug" --formats usdz --to models    # another format, without building again
```
