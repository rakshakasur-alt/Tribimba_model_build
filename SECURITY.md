# Security

## Supported versions

Fixes go into the latest version only.

## Report a problem

Please **don't describe it in a public issue**.

1. If the repository's **Security** tab shows **Report a vulnerability**, use that: only the maintainers can read it.
2. If not, open an issue that says no more than "Security: please contact me", and a maintainer will arrange a private way.

Say what an attacker can do, which version you use, and how to repeat it. Please give us time to publish a fix
before you write about it; you will be named in the changelog if you want.

## What to look at

| Part | What protects it |
|---|---|
| Phone link (`src/phone.py`) | HTTPS on the local network only, a random one-time code, one phone at a time, limits on size and time, no files served from disk |
| Add-ons (`src/addons.py`) | SHA-256 of every package is built into the app; unpacking can't leave its folder |
| Updates (`src/updater.py`) | checksum and publisher's signature must both be right; switched off until `UPDATE_REPO` is set |
| AI models (`src/cutout.py`) | SHA-256 of every file is built in |
| Scan folders from other people | `.npz` files are read without `pickle`, pictures are checked before they are decoded in full |
| Problem reports | logs and reports only; user name, paths and the one-time code are taken out |

The program makes no other connection and sends no telemetry.
