# The Windows installer

`DEPTH-Setup-<version>-<commit>.exe` installs DEPTH for one Windows user, with no administrator rights, into
`%LOCALAPPDATA%\Programs\DEPTH`, with a Start-menu shortcut, a desktop shortcut (optional) and an uninstaller
(Settings > Apps). FathomScan's installer is built the same way, by the same files, and carries DEPTH too.

It is an *online* installer (about 100 MB, most of it DEPTH's networks): it holds DEPTH itself and
[uv](https://docs.astral.sh/uv/), and downloads Python 3.10 and the pinned packages (about 1 GB) while it installs.
So:

- the PC needs internet while installing; nothing else needs to be installed first (no Python, conda or git);
- installing needs no access to GitHub;
- the Updates button of an installed copy takes the newest version from GitHub's main branch (as an archive, so no
  git is needed), once the repository is public.

The environment (`env` in the install folder) is a whole standalone Python with the packages installed into it, not
a venv: a venv's `python.exe` on Windows is a stub that starts the real interpreter as a second process, so the
process ids recorded for worker processes would name the stub. The C++ runtime that PySide6 ships is copied beside
`python.exe`, so numba's parallel loops use OpenMP (thread-safe) as they do in a conda environment.

Uninstalling removes the install folder; settings (in the Windows registry) and registrations stay.

## Building it

Needs git, [uv](https://docs.astral.sh/uv/) (`winget install astral-sh.uv`) and
[Inno Setup 6](https://jrsoftware.org/isinfo.php) (`winget install JRSoftware.InnoSetup`). From a checkout with
nothing uncommitted, with Python 3.10 or newer:

```bat
python installer\build_installer.py
```

It writes `installer\dist\DEPTH-Setup-<version>-<commit>.exe` and prints its SHA-256. In FathomScan's checkout the
same command builds FathomScan's installer, taking DEPTH from a checkout beside it (`--depth <folder>` for another).

| File | What it is |
|---|---|
| `build_installer.py` | exports the committed code, stamps it with its commit, builds the wheels, pins the packages, runs Inno Setup |
| `constraints.txt` | the package versions the programs are tested with; the build holds the pins to them |
| `depth.iss` / `fathomscan.iss` | the Inno Setup script: files, shortcuts, uninstall, running `install_env.ps1` |
| `install_window.ps1` | the window shown while the environment is built (the update window's look): steps, how much has been downloaded, the output on request, Stop |
| `make_wizard_images.py` | draws `wizard/*.bmp`, the mark beside and above the setup wizard's pages (dark, as the windows) |
| `install_env.ps1` | runs on the user's PC: Python, the environment, the packages, a check; log in `setup\install.log` |

`build_installer.py`, `constraints.txt` and `install_env.ps1` are the same in both repositories.

A silent install (for several PCs): `DEPTH-Setup-....exe /VERYSILENT /SUPPRESSMSGBOXES`; the exit code is 1 when the
environment could not be built.

The installer is not code-signed, so Windows SmartScreen shows "unknown publisher" (More info > Run anyway).
