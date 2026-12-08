"""The manual holds together: its pages are all in the navigation, their links land, their pictures exist, the
buttons they name in the opening dialog are the dialog's, the built site (depth_gui/site) is the one built from
these pages, and the Manual buttons open it.

    python tests/test_manual.py
"""

import importlib.util
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
SITE = ROOT / "depth_gui" / "site"
FAILED = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail if not ok else ''}")
    if not ok:
        FAILED.append(name)


def gh_slug(heading: str) -> str:
    return re.sub(r"[^\w\- ]", "", re.sub(r"[*`]", "", heading).lower()).replace(" ", "-")


print("== the pages ==")
pages = {p.stem: p.read_text(encoding="utf-8") for p in sorted(DOCS.glob("*.md"))}
config = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
nav = re.findall(r"^\s+- [^:\n]+: (\w+)\.md\s*$", config, re.M)
check("every page is in the navigation, once", sorted(nav) == sorted(set(pages) - {"MANUAL"}),
      str(sorted(set(nav) ^ (set(pages) - {"MANUAL"}))))
listed = re.findall(r"\]\((\w+)\.md\)", pages["MANUAL"])
check("docs/MANUAL.md lists the same pages, for readers on GitHub", sorted(listed) == sorted(set(nav) - {"index"}),
      str(sorted(set(listed) ^ (set(nav) - {"index"}))))
check("sixteen chapters and the page about building them", len(nav) == 18)
heads = {name: {gh_slug(h) for h in re.findall(r"^#+ (.+)$", text, re.M)} for name, text in pages.items()}
bad = []
for name, text in pages.items():
    for page, anchor in re.findall(r"\]\((\w*)(?:\.md)?(?:#([^)\s]*))?\)", text):
        if re.search(r"\]\(\w+\.(png|jpg)", f"]({page}."):
            continue
        target = page or name
        if target not in pages or (anchor and anchor not in heads[target]):
            bad.append(f"{name}: {page}#{anchor}")
check("every link between the pages lands on a page and a heading", not bad, str(bad))
pics = [(name, p) for name, text in pages.items()
        for p in re.findall(r"!\[[^\]]*\]\(([^)\s]+)\)", re.sub(r"`[^`\n]*`", "", text))]      # not the examples in code
check("their pictures exist", len(pics) >= 10 and all((DOCS / p).is_file() for _n, p in pics),
      str([p for _n, p in pics if not (DOCS / p).is_file()]))
check("every picture says what it shows and carries its class",
      all(re.search(r"!\[[^\]]{20,}\]\(%s\)\{ \.(screenshot|diagram)" % re.escape(p), pages[n]) for n, p in pics))
figs = sorted({p for _n, p in pics if p.startswith("figures/")})
check("three drawn figures, each with its source", len(figs) == 3
      and all((DOCS / f).with_suffix(".svg").is_file() for f in figs))
readme = (ROOT / "README.md").read_text(encoding="utf-8")
targets = re.findall(r"\]\((docs/[^)\s#]+)", readme)
check("the README points into the manual, at files that exist",
      "docs/MANUAL.md" in targets and all((ROOT / t).is_file() for t in targets), str(targets))
picker = (ROOT / "depth_gui" / "picker.py").read_text(encoding="utf-8")
opening = pages["opening_images"]
for label in ("Add a folder...", "Add images...", "Each image is", "a slide with several sections", "one section",
              "Find and place the sections by", "Import the pixels", "Colour images are",
              "Pixel size of the images that do not say it"):
    check(f"the dialog's '{label}' is in both", label in picker and label.replace("...", "…") in opening)

print("\n== written for users anywhere ==")
both = "\n".join(pages.values()) + readme
check("no benchmark tables: no accuracy or timing figures in the manual or the README",
      not re.search(r"(?i)\bmedian\s*/\s*mean\b|\bp90\b|DeepSlice|\d\s*s per section|## Accuracy", both))
check("nothing about one lab or one microscope",
      not re.search(r"(?i)\bthe lab's\b|\bour lab\b|\blab slides\b|\bthis (rig|microscope|PC)\b", both))

print("\n== the built site (depth_gui/site) ==")
spec = importlib.util.spec_from_file_location("build_site", ROOT / "tools" / "docs" / "build_site.py")
build_site = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_site)
stamp = SITE / ".sources"
check("the site is built", (SITE / "index.html").is_file() and stamp.is_file())
check("from these pages (else: python tools/docs/build_site.py --release)",
      stamp.is_file() and stamp.read_text(encoding="ascii").strip() == build_site.fingerprint())
check("a page of the site for every page of the manual",
      all((SITE / f"{name}.html").is_file() for name in nav), str([n for n in nav if not (SITE / f"{n}.html").is_file()]))
html = {name: (SITE / f"{name}.html").read_text(encoding="utf-8") for name in nav if (SITE / f"{name}.html").is_file()}
check("each with its pictures beside it",
      all((SITE / p).is_file() for _n, p in pics), str([p for _n, p in pics if not (SITE / p).is_file()]))
check("nothing is fetched from the internet, and search works from disk",
      (SITE / "search" / "search_index.js").is_file()
      and not any(re.search(r"<(script|link|img)[^>]+(src|href)=\"(https?:)?//", h) for h in html.values()))
check("the site is in the package's data", '"site/**/*"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8"))

print("\n== the Manual buttons ==")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(ROOT))
from PySide6.QtCore import QUrl  # noqa: E402
from PySide6.QtGui import QDesktopServices  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from depth_gui import manual as M  # noqa: E402

app = QApplication.instance() or QApplication([])
check("the site found is this copy's", M.SITE.resolve() == SITE.resolve())
check("the front page, a page, and the front page for a page that is not there",
      M.page_url().toLocalFile().endswith("site/index.html")
      and M.page_url("opening_images").toLocalFile().endswith("site/opening_images.html")
      and M.page_url("no_such_page").toLocalFile().endswith("site/index.html"))
opened = []
keep, QDesktopServices.openUrl = QDesktopServices.openUrl, staticmethod(lambda url: opened.append(QUrl(url)) or True)
try:
    ok = M.show_manual(None, "placing")
finally:
    QDesktopServices.openUrl = keep
check("show_manual hands the page to the web browser", ok and len(opened) == 1
      and opened[0].toLocalFile().endswith("site/placing.html"))
keep_site, M.SITE = M.SITE, ROOT / "no_such_folder"
try:
    check("without the built site, the pages on GitHub",
          M.page_url("placing").toString() == "https://github.com/ryhattori/DEPTH/blob/main/docs/placing.md"
          and M.page_url().toString().endswith("/docs/MANUAL.md"))
finally:
    M.SITE = keep_site
atlasw = (ROOT / "depth_gui" / "atlaswindow.py").read_text(encoding="utf-8")
check("the window and the opening dialog have a Manual button and F1",
      all('"Manual"' in src and "Key_F1" in src and "show_manual" in src for src in (atlasw, picker)))
check("the page the dialog opens exists", 'show_manual(self, "opening_images")' in picker and "opening_images" in pages)

print()
print("FAILED: " + ", ".join(FAILED) if FAILED else "all passed")
sys.exit(1 if FAILED else 0)
