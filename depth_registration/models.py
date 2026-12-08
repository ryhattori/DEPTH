"""DEPTH's model files: where they live, whether they are there, and downloading them.

The weights are not under the code's licence (the section network derives from Meta's DINOv3 and is under the
DINOv3 License). They come with the repository (depth_registration/weights/model-v<version>) and are also a release
asset of it; on first use they are copied from the repository's copy - or, without one, downloaded - into
~/.depth/models/<version> (or $DEPTH_MODELS/<version>), where DEPTH also writes the atlas masks unpacked. Every
file is checked against its SHA-256 below, so a placement always says exactly which weights made it.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path
from typing import Callable, Optional

MODEL_VERSION = "0.5.0"
RELEASE_URL = f"https://github.com/ryhattori/DEPTH/releases/download/model-v{MODEL_VERSION}"
FILES = {
    # name: (bytes, sha256)
    "stage_a.onnx": (38981778, "33944c5bf6713b5962d1ec238af55bfa423249988316808ba9ff3095707758f4"),
    "masks_25.npz": (439024, "08ae59944a8ff7355d716134b2158e2c9350048d9bfee0db02697f11de9c0c76"),
    "DINOv3_LICENSE.md": (7503, "25d122eb8f5b880fd23c736fb6ea8018ee45c12237e00b8a86d14c653904999e"),
    "slide_seg.onnx": (51209371, "57fd0188cf0b9bc24d4bb1db2553a36346bd437b4fcb85528ed4008144a19d73"),  # slides.py
}


class DownloadCancelled(Exception):
    pass


def models_root() -> Path:
    env = os.environ.get("DEPTH_MODELS")
    return Path(env) if env else Path.home() / ".depth" / "models"


def models_dir(version: str = MODEL_VERSION) -> Path:
    return models_root() / version


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def bundled_dir(version: str = MODEL_VERSION) -> Path:
    """The model files that come with the package (the repository's copy), if it has them."""
    return Path(__file__).resolve().parent / "weights" / f"model-v{version}"


def _complete(folder: Path) -> bool:
    return all((folder / n).exists() and (folder / n).stat().st_size == size for n, (size, _) in FILES.items())


def model_installed(folder: Optional[Path] = None) -> bool:
    """All model files present at their expected sizes (the checksums are checked once, when installed). With no
    folder given and none installed, the package's own copy is installed first (checked, a second or two)."""
    if folder is not None:
        return _complete(Path(folder))
    if _complete(models_dir()):
        return True
    if _complete(bundled_dir()):
        try:
            download_model(base_url=str(bundled_dir()))
        except Exception:                                          # noqa: BLE001 - e.g. no room, or not writable
            return False
        return _complete(models_dir())
    return False


def download_size() -> int:
    return sum(size for size, _ in FILES.values())


def download_model(progress: Optional[Callable[[int, int], None]] = None,
                   cancelled: Optional[Callable[[], bool]] = None, base_url: str = RELEASE_URL) -> Path:
    """Download the model files into models_dir(); return that folder. Resumes a partial download.
    `progress(done_bytes, total_bytes)` is called as data arrive; `cancelled()` is polled between blocks.
    `base_url` may also be a local folder (an offline copy of the release)."""
    folder = models_dir()
    folder.mkdir(parents=True, exist_ok=True)
    total = download_size()
    done_before = 0
    for name, (size, sha) in FILES.items():
        dest = folder / name
        if dest.exists() and dest.stat().st_size == size:
            done_before += size
            if progress:
                progress(done_before, total)
            continue
        part = folder / (name + ".part")
        have = part.stat().st_size if part.exists() else 0
        if os.path.isdir(base_url):                                # an offline copy of the release
            r = open(Path(base_url, name), "rb")
            r.seek(have)
        else:
            req = urllib.request.Request(f"{base_url.rstrip('/')}/{name}",
                                         headers={"Range": f"bytes={have}-"} if have else {})
            r = urllib.request.urlopen(req, timeout=120)
            if have and r.status != 206:                           # the server ignored the range: start again
                have = 0
        with r:
            with open(part, "ab" if have else "wb") as f:
                while True:
                    if cancelled and cancelled():
                        raise DownloadCancelled("download cancelled")
                    block = r.read(1 << 20)
                    if not block:
                        break
                    f.write(block)
                    have += len(block)
                    if progress:
                        progress(done_before + have, total)
        got = _sha256(part)
        if got != sha:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"{name}: checksum {got} does not match the release's {sha}")
        os.replace(part, dest)
        done_before += size
    return folder
