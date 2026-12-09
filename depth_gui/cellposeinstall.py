"""'Install Cellpose...': Cellpose is no part of DEPTH's install, and is offered where the Cellpose finder is chosen.

The dialog says what will be fetched and from where, lets the user choose the line (Cellpose 4, Cellpose-SAM, or
Cellpose 3) and whether PyTorch is the GPU's, and runs pip in this Python, its output shown. Nothing is fetched before
Install is pressed.
"""
from __future__ import annotations

import html
import importlib
import shutil
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import QProcess
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QDialog, QDialogButtonBox, QLabel, QPlainTextEdit, QRadioButton, QVBoxLayout,
)

from . import cellposefinder as CP

TORCH_GPU_INDEX = "https://download.pytorch.org/whl/cu126"      # PyTorch's own index: PyPI's Windows build has no GPU
KEEP = "numpy<2"                        # DEPTH's own pin (pyproject's gui extra): the install must not move it


def python_exe() -> str:
    """This Python's console program (the window may run under pythonw, which pip's output is lost on)."""
    exe = Path(sys.executable)
    if exe.name.lower().startswith("pythonw"):
        con = exe.with_name("python" + exe.name[len("pythonw"):])
        if con.exists():
            return str(con)
    return str(exe)


def nvidia_gpu() -> str:
    """The NVIDIA GPU's name where there is one (nvidia-smi answers), else ""."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return ""
    try:
        r = subprocess.run([exe, "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
                           timeout=10, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return r.stdout.strip().splitlines()[0].strip() if r.returncode == 0 and r.stdout.strip() else ""
    except Exception:  # noqa: BLE001
        return ""


def commands(line: int, gpu: bool) -> list:
    """The pip commands (argument lists, after `python -m pip`) for Cellpose `line` (3 or 4), PyTorch the GPU's or
    not: the GPU's PyTorch first, from PyTorch's index, so that Cellpose finds it there and fetches no other."""
    cmds = []
    if gpu:
        cmds.append(["install", "torch", "torchvision", "--index-url", TORCH_GPU_INDEX])
    cmds.append(["install", "cellpose<4" if line == 3 else "cellpose>=4", KEEP])
    return cmds


class InstallDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Install Cellpose")
        self.resize(640, 520)
        self.gpu_name = nvidia_gpu()
        self._queue: list = []
        self.ok = False
        lay = QVBoxLayout(self)
        text = QLabel(
            "<b>Cellpose</b> (Stringer, Pachitariu et al.) finds single cells with a neural network - for images in "
            "which cells are resolved (10x, 20x and finer). It is a separate program by its own authors, installed "
            "into DEPTH's Python from the Python Package Index together with PyTorch; its models are downloaded from "
            "its authors' servers the first time it runs. Its code is under the BSD 3-clause license; its authors "
            "state that the models are trained on data licensed CC-BY-NC (cellpose.org).")
        text.setWordWrap(True)
        lay.addWidget(text)
        self.grp = QButtonGroup(self)
        self.rb4 = QRadioButton("Cellpose 4 (Cellpose-SAM): nuclei and cell bodies with one large model - "
                                "needs an NVIDIA GPU to be practical")
        self.rb3 = QRadioButton("Cellpose 3: its nuclei and cell-body (cyto3) models - lighter, usable without a GPU "
                                "(minutes a section)")
        for i, rb in ((4, self.rb4), (3, self.rb3)):
            self.grp.addButton(rb, i)
            lay.addWidget(rb)
        self.chk_gpu = QCheckBox("PyTorch for the NVIDIA GPU"
                                 + (f" ({self.gpu_name}) - about 3 GB" if self.gpu_name else " - none found here"))
        self.chk_gpu.setEnabled(bool(self.gpu_name))
        self.chk_gpu.setChecked(bool(self.gpu_name))
        lay.addWidget(self.chk_gpu)
        (self.rb4 if self.gpu_name else self.rb3).setChecked(True)
        self.lbl = QLabel("")
        self.lbl.setWordWrap(True)
        lay.addWidget(self.lbl)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        lay.addWidget(self.out, 1)
        self.box = QDialogButtonBox()
        self.b_install = self.box.addButton("Install", QDialogButtonBox.AcceptRole)
        self.b_close = self.box.addButton("Close", QDialogButtonBox.RejectRole)
        self.b_install.clicked.connect(self._install)
        self.b_close.clicked.connect(self.reject)
        lay.addWidget(self.box)
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(self._finished)
        self.grp.idToggled.connect(lambda *_: self._describe())
        self.chk_gpu.toggled.connect(lambda _: self._describe())
        self._describe()

    def _cmds(self) -> list:
        return commands(self.grp.checkedId(), self.chk_gpu.isChecked() and self.chk_gpu.isEnabled())

    def _describe(self) -> None:
        was = CP.installed_version()
        lines = [html.escape("python -m pip " + " ".join(f'"{a}"' if "<" in a or ">" in a else a for a in c))
                 for c in self._cmds()]
        self.lbl.setText((f"Installed now: Cellpose {was} (this replaces it). " if was else "")
                         + "Install will run, in DEPTH's Python (" + html.escape(python_exe()) + "):<br><code>"
                         + "<br>".join(lines) + "</code>")

    def _install(self) -> None:
        self._queue = self._cmds()
        self.b_install.setEnabled(False)
        for w in (self.rb3, self.rb4, self.chk_gpu):
            w.setEnabled(False)
        self._next()

    def _next(self) -> None:
        cmd = self._queue.pop(0)
        self.out.appendPlainText(f"> python -m pip {' '.join(cmd)}\n")
        self.proc.start(python_exe(), ["-m", "pip", "--disable-pip-version-check", "--no-input", *cmd])

    def _read(self) -> None:
        text = bytes(self.proc.readAllStandardOutput()).decode("utf-8", "replace")
        self.out.moveCursor(self.out.textCursor().End)
        self.out.insertPlainText(text)
        self.out.ensureCursorVisible()

    def _finished(self, code: int, _status=None) -> None:
        self._read()
        if code != 0:
            self.out.appendPlainText(f"\npip ended with an error ({code}): Cellpose was not installed.")
            self.b_install.setEnabled(True)
            self.b_install.setText("Try again")
            return
        if self._queue:
            self._next()
            return
        importlib.invalidate_caches()
        v = CP.installed_version()
        self.ok = v is not None
        self.out.appendPlainText(f"\nCellpose {v} is installed. Its model is downloaded the first time it runs."
                                 if self.ok else "\npip finished, but Cellpose is not found: restart DEPTH.")
        self.b_close.setText("Done")

    def reject(self) -> None:
        if self.proc.state() != QProcess.NotRunning:
            self.proc.kill()
            self.proc.waitForFinished(3000)
        super().reject()


def offer(parent=None) -> bool:
    """Show the dialog; True where Cellpose is installed when it closes."""
    d = InstallDialog(parent)
    d.exec()
    return CP.installed_version() is not None
