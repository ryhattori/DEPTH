"""DEPTH on its own: open slides or section images from any microscope and register them to the atlas.

    python -m depth_gui [images, folders or an atlas_series.json ...]
    depth [...]                                  (the same, once installed)

With nothing named it asks (the picker: picker.py). What is opened is a series of slides; each image becomes a
slide folder beside it (importing.py), and the window (atlaswindow.py) is the one FathomScan opens after a scan.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Optional

log = logging.getLogger("depth")
APP_ID = "HattoriLab.DEPTH"                                     # the program's identity to Windows (its taskbar button)


def _same(a, b) -> bool:
    return [Path(x).resolve() for x in a] == [Path(x).resolve() for x in b]


def series_for(folders: list, parent=None) -> Optional[Path]:
    """The folder to open the window on so that it shows `folders` as one series, in this order: a series file is
    written beside the first slide (asking before another series' list there is replaced; the slides' own
    registrations are never touched). None: canceled."""
    from . import atlas as A                                    # noqa: PLC0415
    first = Path(folders[0])
    path = first / A.SERIES_FILE
    if len(folders) == 1 and not path.exists():
        return first
    if path.exists():
        try:
            had, cfg = A.load_series(path)
        except Exception:                                       # noqa: BLE001 - unreadable: written again
            had, cfg = [], {}
        if _same(had, folders):
            return first
        from PySide6.QtWidgets import QMessageBox               # noqa: PLC0415
        box = QMessageBox(QMessageBox.Question, "A series of slides",
                          f"{first.name} already starts a series of {len(had)} slide{'s' if len(had) != 1 else ''}."
                          f"\n\nOpen that series, or start a new one with the {len(folders)} chosen now? (Each "
                          "slide keeps its sections and their placements either way.)", parent=parent)
        b_old = box.addButton("Open that series", QMessageBox.AcceptRole)
        b_new = box.addButton("Start a new one", QMessageBox.DestructiveRole)
        box.addButton(QMessageBox.Cancel)
        box.exec()
        if box.clickedButton() is b_old:
            return first
        if box.clickedButton() is not b_new:
            return None
        A.save_series(path, folders, cfg)
        return first
    A.save_series(path, folders, {})
    return first


def folders_of(paths: list, parent=None) -> list:
    """What was named on the command line as slide folders: a series file's own, scans' folders, images imported
    (through the picker when any is an image, so that its questions are asked)."""
    from . import atlas as A                                    # noqa: PLC0415
    from . import atlaswindow as AW                             # noqa: PLC0415
    paths = [Path(p) for p in paths]
    if len(paths) == 1 and paths[0].is_file() and paths[0].suffix.lower() == ".json":
        doc = json.loads(paths[0].read_text())
        if "slides" in doc:
            return [paths[0].parent]
        raise ValueError(f"{paths[0].name} is not a series file")
    if paths and all(p.is_dir() and AW.stitched_folder(p) is not None for p in paths):
        return [AW.stitched_folder(p) for p in paths]
    start = str(AW._settings().value("atlas/slide_dir", str(Path.home())))
    return AW.pick_slides(parent, "DEPTH: open slides or section images", start, (), paths)


_OPEN: list = []                                               # windows opened from another (kept alive here)


def open_window(paths=(), parent=None, owner=False):
    """The atlas window on what `paths` name (asked for when empty), or None if nothing was chosen. `parent`: the
    window the questions are asked over; `owner`: the new window's own parent when that is another (a window
    opening its successor, which must outlive it) - by default the same."""
    from PySide6.QtCore import QTimer                           # noqa: PLC0415
    while True:                                                 # an opening canceled: the slides asked for again
        w = _open_once(paths, parent, owner)
        if w is not _CANCELLED:
            break
        paths = ()
    if w is None:
        return None
    w.setWindowTitle(f"DEPTH - {w.windowTitle()}" if w.windowTitle() else "DEPTH")
    if owner is not False:
        _OPEN[:] = [w]                                          # (the one before goes with its window)
    w.show()
    QTimer.singleShot(0, w.explore_if_placed)
    return w


_CANCELLED = object()


def _open_once(paths, parent, owner):
    """open_window's one try: the window (not yet shown), None (nothing chosen, or it failed), or _CANCELLED
    (its opening was stopped with Cancel)."""
    from . import atlaswindow as AW                             # noqa: PLC0415
    from PySide6.QtWidgets import QMessageBox                   # noqa: PLC0415
    try:
        folders = folders_of(list(paths), parent)
    except Exception as exc:                                    # noqa: BLE001
        QMessageBox.warning(parent, "DEPTH", str(exc))
        return None
    if not folders:
        return None
    AW._settings().setValue("atlas/slide_dir", str(Path(folders[0]).parent))
    first = series_for(folders, parent)
    if first is None:
        return None
    dlg, progress = _opening_progress(parent)
    try:
        w = AW.AtlasWindow(first, parent if owner is False else owner, progress=progress)
    except AW.OpeningCancelled:
        dlg.close()
        log.info("opening canceled")
        return _CANCELLED
    except Exception as exc:                                    # noqa: BLE001
        dlg.close()
        log.exception("could not open the window")
        QMessageBox.warning(parent, "Could not open", str(exc))
        return None
    dlg.close()
    from PySide6.QtWidgets import QApplication                  # noqa: PLC0415
    QApplication.processEvents()                                # gone from the screen before the window is drawn
    return w


def _opening_progress(parent):
    """A small window that says what the opening is doing - reading the slides, finding their sections - and
    a `progress(text, done, total)` that updates it (text None: only kept drawn). The atlas window is built on
    this thread and shows only when it is ready, which on a fresh series can take minutes: without this nothing
    at all is on screen meanwhile. Its Cancel (or closing it) makes the next report raise OpeningCancelled."""
    from PySide6.QtCore import Qt                               # noqa: PLC0415
    from PySide6.QtWidgets import QApplication                  # noqa: PLC0415
    from .atlaswindow import OpeningCancelled                   # noqa: PLC0415
    from .widgets import ProgressDialog                         # noqa: PLC0415
    dlg = ProgressDialog("Opening the slides...", "Cancel", 0, 0, parent)
    dlg.setWindowTitle("DEPTH")
    dlg.setWindowModality(Qt.ApplicationModal)
    dlg.setAutoClose(False)
    dlg.setAutoReset(False)
    dlg.setMinimumDuration(0)
    dlg.show()
    QApplication.processEvents()

    def progress(text, done=None, total=None):
        if dlg.wasCanceled():
            raise OpeningCancelled
        if text is not None:
            dlg.setLabelText(text)
        if total is not None:
            if dlg.maximum() != total:
                dlg.setRange(0, total)                          # 0: a busy bar (a step of no known length)
            dlg.setValue(done or 0)
        QApplication.processEvents()
        if dlg.wasCanceled():
            raise OpeningCancelled
    return dlg, progress


def app_icon():
    """DEPTH's mark, at every size Windows may ask for (assets/depth.ico, made by tools/make_icon.py). Without
    the file the program keeps the default icon."""
    from PySide6.QtGui import QIcon                             # noqa: PLC0415
    path = Path(__file__).resolve().parent / "assets" / "depth.ico"
    return QIcon(str(path)) if path.exists() else QIcon()


def _claim_taskbar_identity() -> None:
    """Tell Windows this is DEPTH, not python.exe: without an AppUserModelID of its own the taskbar shows the
    interpreter's icon and groups DEPTH with every other Python window. Before the first window exists."""
    from . import taskbar                                       # noqa: PLC0415
    taskbar.claim(APP_ID)


def _name_windows_on_taskbar(app) -> None:
    """Every window's taskbar button reads DEPTH, shows DEPTH's icon from its file, and starts DEPTH when pinned
    (taskbar.py): left to itself Windows calls the button "Python" and can lose its icon after start-up."""
    from . import taskbar                                       # noqa: PLC0415
    icon = Path(__file__).resolve().parent / "assets" / "depth.ico"
    taskbar.Identity(APP_ID, "DEPTH", icon, taskbar.relaunch_command("depth_gui")).install(app)


_STACKS = []                                                    # the stacks file, kept open while DEPTH runs


def _dump_stacks_if_asked() -> Optional[Path]:
    """With the environment variable DEPTH_STACKS set, every thread's stack written to a file every few seconds,
    so that a run that is slow or seems stuck shows where it waits. DEPTH_STACKS is the file (a folder: a file
    `DEPTH_stacks.txt` in it; "1": that file in the home folder); DEPTH_STACKS_EVERY the seconds between
    (default 5). The file is started afresh at each start. Returns the file, or None when not asked."""
    import faulthandler                                         # noqa: PLC0415
    import os                                                   # noqa: PLC0415
    want = os.environ.get("DEPTH_STACKS", "").strip()
    if not want or want == "0":
        return None
    path = Path.home() / "DEPTH_stacks.txt" if want == "1" else Path(want).expanduser()
    if path.is_dir():
        path = path / "DEPTH_stacks.txt"
    try:
        every = max(1.0, float(os.environ.get("DEPTH_STACKS_EVERY", "5")))
    except ValueError:
        every = 5.0
    try:
        fh = open(path, "w", encoding="utf-8")                  # noqa: SIM115 - open for the program's life
    except OSError as exc:
        log.warning("DEPTH_STACKS: cannot write %s (%s)", path, exc)
        return None
    _STACKS.append(fh)
    fh.write(f"DEPTH stacks, every {every:g} s, from {__import__('time').strftime('%Y-%m-%d %H:%M:%S')}\n")
    fh.flush()
    faulthandler.dump_traceback_later(every, repeat=True, file=fh)
    log.info("DEPTH_STACKS: every thread's stack written to %s every %g s", path, every)
    return path


def main(argv: Optional[list] = None) -> int:
    logging.basicConfig(level=logging.INFO)
    _dump_stacks_if_asked()
    _claim_taskbar_identity()
    argv = list(sys.argv[1:] if argv is None else argv)
    from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget   # noqa: PLC0415
    from .widgets import build_stylesheet                       # noqa: PLC0415
    from . import atlas as A                                    # noqa: PLC0415
    A.DEPTH_WORKERS = 0                                         # DEPTH's fits in processes of their own (automatic),
    A.FIT_PROCESSES = 0                                         # and the pieces' fit to the atlas: as in FathomScan
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("DEPTH")
    app.setOrganizationName("DEPTH")
    app.setWindowIcon(app_icon())                               # every window and dialog, and the taskbar
    _name_windows_on_taskbar(app)
    app.setStyleSheet(build_stylesheet())
    try:                                                        # DEPTH's networks, from the package's copy if needed
        import depth_registration as D                          # noqa: PLC0415, N812
        if not D.model_installed():
            log.warning("DEPTH's model files are not installed; the window offers to download them")
    except Exception as exc:                                    # noqa: BLE001
        log.warning("DEPTH's library: %s", exc)
    from . import picker                                        # noqa: PLC0415
    window = None
    while window is None:
        window = open_window(argv)
        if window is None:
            if picker.UPDATING:                                 # the picker's Updates is updating DEPTH: it ends
                return picker.end_without_window(0)
            if argv:                                            # what was named could not be opened: ask instead
                argv = []
                continue
            return picker.end_without_window(0)
    try:                                                        # a 3-D surface from the start (see FathomScan's gui.main:
        from PySide6.QtQuickWidgets import QQuickWidget         # a view added later makes Windows recreate the window)
        surface = QWidget(window)
        QVBoxLayout(surface).addWidget(QQuickWidget())
        surface.hide()
    except Exception as exc:                                    # noqa: BLE001
        log.debug("3-D surface: %s", exc)
    if getattr(window, "b_updates", None) is not None:          # a newer DEPTH? (at most once a day, in the background)
        window.b_updates.checked.connect(picker._remember_update_states)   # (a picker opened later shows it too)
        pending = picker.running_check()
        if picker.UPDATE_STATES is not None:                    # the picker's check, as it found
            window.b_updates.set_states(picker.UPDATE_STATES)
        elif pending is not None:                               # the picker's check, still running: its answer here
            pending.done.connect(window.b_updates._found)
        else:
            window.b_updates.schedule_check()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
