Turn photos or a video of an object into a measured, textured 3D model, on a normal PC: two cores, 4 GB of memory, no graphics card needed. Everything runs on your
computer; nothing is uploaded.

## New in 1.0.1

- **The 3D view shows your model.** In the installed 1.0.0 it stayed empty, because a file was missing from the installers. Models made with 1.0.0 are fine and show up as they are.
- **No hole in the wall of a thin bowl** that was photographed well. Whether 1.0.0 left one could differ between a build with and without the graphics card. To get rid of such a
  hole, build the scan again.

## Download

| Your system | File | How to install |
|---|---|---|
| Windows 10/11, 64-bit | the `.exe` | Run it. Windows shows a blue notice, because the installer is not signed yet: *More info → Run anyway* |
| Ubuntu 22.04 or newer, Debian 12 or newer, 64-bit Intel/AMD | the `.deb` | `sudo apt install ./photogrammetry_*_amd64.deb`, then start **Photogrammetry** from the menu |

`checksums.txt` holds the SHA-256 of both files.

## Good to know

- It works best with bowls, plates and other solid items, photographed from all sides with the phone page of the app. See-through items don't come out well.
- Photos that were not taken with the app can leave holes, or part of the photos unused. Look at the model from all sides, also when the app calls it "good".
- **Use graphics card** works on Windows only (DirectX 12). Without it a model of 40 photos takes about 3 to 4 minutes on two cores.
- On Linux, taking photos with a phone or a webcam has not been tested yet; importing photos has.

[User guide](https://github.com/rakshakasur-alt/Tribimba_model_build/blob/main/docs/user-guide.md) ·
[Troubleshooting](https://github.com/rakshakasur-alt/Tribimba_model_build/blob/main/docs/troubleshooting.md) ·
[All changes](https://github.com/rakshakasur-alt/Tribimba_model_build/blob/main/CHANGELOG.md)
