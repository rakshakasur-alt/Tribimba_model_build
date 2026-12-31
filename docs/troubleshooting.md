# Troubleshooting and known limits

## Troubleshooting

| Problem | Fix |
|---|---|
| Phone can't open the page | Same Wi-Fi? Windows: allow the app on private networks in the firewall. Linux: `sudo ufw allow 8443/tcp`. Port in use → Settings → port |
| Linux: `cannot open shared object file`, or `could not load the Qt platform plugin "xcb"` | A system library is missing: install the packages listed in the README under *Install from source* |
| **Use graphics card** is greyed out | It needs DirectX 12, so it works on Windows only. On Linux the AI models run on the processor |
| "Only N photos could be placed" | Item too plain/shiny/dark: add light, put the mat under it, take photos closer together |
| "More photos are needed" after a scan | Leave the item and the light as they are, press **Add photos** and walk to the grey parts of the ring |
| Checked as **Failed** or **Usable** | The list under the size says what is wrong and what to do. Failed: a side was never photographed, background was built with the item, or the model doesn't match the photos |
| "… could not be joined to the others", or `groups` over 1 in the report | A part of the photos was left out: take some in between, in small steps, above all on the way from the side views to the ones from above |
| Photos turned down as "blurry" at import | They are much less sharp than the rest of the set. They stay in your own folder; the reason stands under *Photos* next to the model |
| No size in the report | The mat was not seen: keep it in view, or enter a known size |
| Model has a lid / bulges | Plain surfaces can't be refined from colour; add texture (e.g. tape marks) or more photos |
| 3D preview is off | Graphics driver too old: update it, or open the model in Blender/MeshLab |
| Capture guidance seems wrong | Settings → "Save capture diagnostics", scan once: `<scan>/diagnostics/` gets a guidance log and a small picture every 2 s (stays on this PC, deleted with the scan; Report a problem adds the log, never the pictures). CLI: `capture --diagnostics` |
| `core_v3.dll is missing` (from source) | Compile it once: `python src/native.py` |
| "the cut-out model is not installed" in the log (from source) | Download the models once: `python src/cutout.py` |

## Known limits

- **Imported photos have no compass or tilt data.** Photos from steeply above are then harder to join to the side views, and a whole group can be left out. Where that happens, thin walls can come out with a hole, and the check can still say *Good*: look at *Photos used* and turn the model round once. A scan with the phone link does not have this problem to the same degree.
- Hollows (bowls, cups) need photos looking into them and visible texture inside; thin walls can come out ~1 mm too thick.
- What no photo sees is guessed: take photos from above too, or a lid stays rough and can change the measured height.
- Shiny and see-through items give their outer shape, but a rough surface, and their picture is painted on. An item under a glass
  dome gets the glass as a see-through part, in GLB only. Washable matte spray or powder still gives the best result.
- Thin loose parts, such as a mouse's cable, can lack a loop that lies far from the item.
- Big items need photos all round as well: with a gap of a quarter turn, only the photos of one side are used.
- Don't move or turn the item between two photos.
- Phone frames are limited to the browser stream (about 1080p).
