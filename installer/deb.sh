#!/bin/sh
# Package for Ubuntu and Debian:  sh installer/deb.sh   (after pyinstaller installer/photogrammetry.spec)
# -> installer/Output/photogrammetry_<version>_amd64.deb. It runs on the system it was built on and on newer ones: build it on the oldest one supported.
set -eu
cd "$(dirname "$0")/.."
version=$(sed -n 's/^__version__ = "\([0-9.]*\)".*/\1/p' src/util.py)
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
mkdir -p "$root/DEBIAN" "$root/opt" "$root/usr/bin" "$root/usr/share/applications" "$root/usr/share/doc/photogrammetry" installer/Output
cp -a dist/Photogrammetry "$root/opt/photogrammetry"
ln -s /opt/photogrammetry/Photogrammetry "$root/usr/bin/photogrammetry"
cat LICENSE THIRD_PARTY_NOTICES.txt > "$root/usr/share/doc/photogrammetry/copyright"
cat > "$root/usr/share/applications/photogrammetry.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Photogrammetry
Comment=Photos or video of an object become a measured 3D model
Exec=photogrammetry
Icon=applications-graphics
Categories=Graphics;3DGraphics;
EOF
cat > "$root/DEBIAN/control" <<EOF
Package: photogrammetry
Version: $version
Architecture: amd64
Maintainer: Photogrammetry project <228685105+rakshakasur-alt@users.noreply.github.com>
Homepage: https://github.com/rakshakasur-alt/Tribimba_model_build
Section: graphics
Priority: optional
Installed-Size: $(du -sk "$root/opt" | cut -f1)
Depends: libc6 (>= 2.35), libstdc++6, libegl1, libgl1, libdbus-1-3, libfontconfig1, libsm6, libxext6, libxkbcommon-x11-0, libxcb-cursor0, libxcb-icccm4, libxcb-image0, libxcb-keysyms1, libxcb-randr0, libxcb-render-util0, libxcb-shape0, libxcb-xkb1
Description: Photos or video of an object become a measured 3D model
 Works on normal PCs with two cores and 4 GB of memory, without a graphics card.
 Everything runs on this computer: nothing is uploaded, and there is no account.
EOF
chmod -R u=rwX,go=rX "$root"
dpkg-deb --root-owner-group -Zxz --build "$root" "installer/Output/photogrammetry_${version}_amd64.deb"
