"""Image files of other microscopes read and made slides: readers.py, importing.py, the picker (picker.py).

Run: python tests/test_import.py   (exit code 0 when every check passes)
"""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _isolate  # noqa: F401,E402 - scratch settings

from depth_gui import atlas as A  # noqa: E402
from depth_gui import importing, readers  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="depth_import_test_"))
FAILED = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(("  ok   " if ok else "  FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILED.append(name)


def section_image(h=600, w=800, seed=0) -> np.ndarray:
    """A bright blob of 'tissue' with texture on a dark ground."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    body = (((yy - h / 2) / (h * 0.32)) ** 2 + ((xx - w / 2) / (w * 0.36)) ** 2) < 1
    img = rng.normal(120, 10, (h, w))
    img[body] += 1500 + rng.normal(0, 200, int(body.sum()))
    return np.clip(img, 1, 65535).astype(np.uint16)


def main() -> int:
    rng = np.random.default_rng(1)
    a = (rng.random((3, 300, 400)) * 4000 + 1).astype(np.uint16)

    print("TIFF family")
    tifffile.imwrite(TMP / "ome.ome.tif", a, metadata={
        "axes": "CYX", "Channel": {"Name": ["DAPI", "GFP", "tdTomato"]}, "PhysicalSizeX": 0.65,
        "PhysicalSizeXUnit": "µm", "PhysicalSizeY": 0.65, "PhysicalSizeYUnit": "µm"})
    sc = readers.scenes(TMP / "ome.ome.tif")[0]
    check("OME-TIFF: channel names and pixel size from the file",
          sc.channels == ["DAPI", "GFP", "tdTomato"] and abs(sc.um_per_px - 0.65) < 1e-6 and sc.shape == (300, 400))
    ch, um, rgb = readers.read(TMP / "ome.ome.tif")
    check("OME-TIFF: pixels as written", all(np.array_equal(ch[n], a[i]) for i, n in enumerate(sc.channels)) and not rgb)

    z = (rng.random((5, 2, 300, 400)) * 4000).astype(np.uint16)
    tifffile.imwrite(TMP / "ij.tif", z, imagej=True, resolution=(1 / 1.3, 1 / 1.3),
                     metadata={"axes": "ZCYX", "unit": "micron"})
    sc = readers.scenes(TMP / "ij.tif")[0]
    ch, um, _ = readers.read(TMP / "ij.tif")
    check("ImageJ z-stack: two channels, five planes, micrometers", sc.channels == ["c1", "c2"] and sc.planes == 5
          and abs(um - 1.3) < 1e-3)
    check("ImageJ z-stack: the brightest value through the stack",
          np.array_equal(ch["c1"], z[:, 0].max(0)) and np.array_equal(ch["c2"], z[:, 1].max(0)))

    tifffile.imwrite(TMP / "gray.tif", a[0], resolution=(1e4 / 2.0, 1e4 / 2.0), resolutionunit="CENTIMETER")
    sc = readers.scenes(TMP / "gray.tif")[0]
    check("plain TIFF: one channel, pixel size from the resolution tags", sc.channels == ["gray"] and abs(sc.um_per_px - 2) < 1e-6)

    tifffile.imwrite(TMP / "dpi.tif", a[0], resolution=(72, 72), resolutionunit="INCH")
    check("a TIFF at 72 dpi says nothing of the specimen", readers.scenes(TMP / "dpi.tif")[0].um_per_px is None)

    big = (rng.random((2, 1024, 1024)) * 4000).astype(np.uint16)
    with tifffile.TiffWriter(TMP / "pyr.ome.tif") as tw:
        tw.write(big, subifds=2, tile=(256, 256), metadata={"axes": "CYX", "PhysicalSizeX": 0.325,
                                                            "PhysicalSizeY": 0.325})
        tw.write(big[:, ::2, ::2], subfiletype=1, tile=(256, 256))
        tw.write(big[:, ::4, ::4], subfiletype=1, tile=(256, 256))
    ch, um, _ = readers.read(TMP / "pyr.ome.tif", 0, 4)
    check("pyramid: a quarter read from its own level", ch["c1"].shape == (256, 256)
          and np.array_equal(ch["c1"], big[0, ::4, ::4]) and abs(um - 0.325) < 1e-6)
    ch, _, _ = readers.read(TMP / "gray.tif", 0, 2)
    check("no pyramid: halved by block means", ch["gray"].shape == (150, 200)
          and abs(float(ch["gray"][0, 0]) - a[0, :2, :2].mean()) <= 0.5)

    two = TMP / "two.ome.tif"
    with tifffile.TiffWriter(two) as tw:
        tw.write(a[:2], metadata={"axes": "CYX", "PhysicalSizeX": 1.0, "PhysicalSizeY": 1.0})
        tw.write(a[:1, :200, :300], metadata={"axes": "CYX", "PhysicalSizeX": 2.0, "PhysicalSizeY": 2.0})
    sc = readers.scenes(two)
    check("a file of two images: two scenes, each its own size and pixel size",
          len(sc) == 2 and sc[1].shape == (200, 300) and abs(sc[1].um_per_px - 2.0) < 1e-6, str(sc))

    print("color pictures")
    rgbimg = np.full((300, 400, 3), 230, np.uint8)
    rgbimg[100:200, 150:300] = (120, 60, 140)
    tifffile.imwrite(TMP / "bf.tif", rgbimg, photometric="rgb")
    from PIL import Image
    Image.fromarray(rgbimg).save(TMP / "bf.png")
    Image.fromarray(rgbimg).save(TMP / "bf.jpg", quality=95)
    for name in ("bf.tif", "bf.png", "bf.jpg"):
        sc = readers.scenes(TMP / name)[0]
        ch, um, rgb = readers.read(TMP / name)
        check(f"{name}: red, green, blue", sc.rgb and rgb and list(ch) == ["red", "green", "blue"]
              and ch["red"].shape == (300, 400))

    print("axes")
    ch, rgb = readers.to_channels(np.zeros((2, 3, 4, 10, 12)), "TCZYX", ["a", "b", "c"])
    check("TCZYX: first time point, Z projected, channels named", list(ch) == ["a", "b", "c"] and ch["a"].shape == (10, 12))
    ch, rgb = readers.to_channels(np.zeros((4, 10, 12)), "IYX")
    check("an axis of no known meaning with no channel axis: the channels", list(ch) == ["c1", "c2", "c3", "c4"])
    check("names made fit for file names, none twice",
          readers.clean_names(["Alexa Fluor 488", "Alexa Fluor 488", "", "DAPI/405"], 4)
          == ["Alexa-Fluor-488", "Alexa-Fluor-488-2", "c3", "DAPI-405"])

    print("a missing reader is named")
    (TMP / "x.nd2").write_bytes(b"not a file")
    try:
        readers.scenes(TMP / "x.nd2")
        check("an unreadable .nd2 raises", False)
    except readers.NoReader as exc:
        check("nd2 not installed: the error says what to install", "pip install nd2" in str(exc))
    except ValueError:
        check("nd2 installed: the error says the file could not be read", True)

    print("import")
    out = importing.import_image(TMP / "ome.ome.tif", None, channels={"DAPI": "DAPI", "tdTomato": "568"})
    s = A.Slide.from_folder(out)
    check("chosen channels kept under their new names, the rest left out", sorted(s.channels) == ["568", "DAPI"])
    check("the slide has the file's pixel size", abs(s.um_per_px - 0.65) < 1e-4)
    check("the pixels are the file's", np.array_equal(tifffile.imread(out / "stitched_ch568.tif"), a[2]))
    stamp = (out / importing.MARK).stat().st_mtime_ns
    again = importing.import_image(TMP / "ome.ome.tif", None, channels={"DAPI": "DAPI", "tdTomato": "568"})
    check("the same import again writes nothing", again == out and (out / importing.MARK).stat().st_mtime_ns == stamp)
    importing.import_image(TMP / "ome.ome.tif", None, channels={"DAPI": "DAPI", "tdTomato": "568"}, one_section=True)
    check("told it is one section: marked so, pixels not rewritten", importing.is_one_section(out)
          and (out / "stitched_ch568.tif").exists())
    out2 = importing.import_image(two, None, scene=1)
    check("a second scene gets its own folder", out2 != importing.slide_folder(two, 0) and out2.name.endswith("_scene2_atlas"))
    out = importing.import_image(TMP / "gray.tif", 5.0, shrink=2)
    check("halved: the pixel size doubles (the file's own, not the one given)",
          abs(A.Slide.from_folder(out).um_per_px - 4.0) < 1e-3)
    out = importing.import_image(TMP / "bf.png", 5.0)
    s = A.Slide.from_folder(out)
    t = tifffile.imread(out / "stitched_chtissue.tif")
    check("bright field: a 'tissue' channel, bright where the tissue is dark", "tissue" in s.channels
          and t[150, 200] > 20 * t[10, 10] and t.min() >= 1)
    check("the pixel size given is used when the file has none", abs(s.um_per_px - 5.0) < 1e-3)
    rgb = {n: np.full((300, 400), 230, np.uint8) for n in readers.RGB_NAMES}
    for a in rgb.values():
        a[100:200, 150:250] = 60                                # tissue
        a[:, :240] = np.where(np.arange(300)[:, None] < 280, a[:, :240], 0)
        a[:, 260:] = 0                                          # most of the frame never scanned: pure black
    t = importing.inverted_grey(rgb)
    check("bright field with most of the frame not scanned: still bright field, the unscanned part 'no image'",
          importing.looks_brightfield(rgb) and t[10, 300] == 0 and t[150, 200] > 20 * t[10, 10] >= 20)
    meta = {"ImageDocument": {"Metadata": {
        "Information": {"Image": {"Dimensions": {"Channels": {"Channel": [{"@Id": "Channel:1"}, {"@Id": "Channel:2"}]}}}},
        "DisplaySetting": {"Channels": {"Channel": [{"@Id": "Channel:1", "@Name": "DAPI"},
                                                    {"@Id": "Channel:2", "@Name": "EGFP"}]}}}}}
    check("CZI: channel names from the display settings when the image lists only ids",
          readers._czi_names(meta, 2) == ["DAPI", "EGFP"])
    check("the channel to find and place by: the tissue, a nuclear stain, a UV line, else the first",
          importing.guess_registration_channel(["red", "tissue"]) == "tissue"
          and importing.guess_registration_channel(["GFP", "Hoechst"]) == "Hoechst"
          and importing.guess_registration_channel(["488", "405", "561"]) == "405"
          and importing.guess_registration_channel(["GFP", "mCherry"]) == "GFP")
    from depth_gui.atlaswindow import _start_channel  # noqa: PLC0415
    check("the window's channel lists start on the remembered channel where the images have it, else on the nuclear "
          "stain - not on the first channel",
          _start_channel(["GFP", "DAPI", "AF647"], "385") == "DAPI"
          and _start_channel(["488", "405", "561"], "") == "405"
          and _start_channel(["385", "473", "568"], "568") == "568"
          and _start_channel(["GFP", "mCherry"], "385") == "GFP")
    check("a very large slide is offered smaller, a small one as it is",
          importing.suggest_shrink((80000, 120000), 0.25) >= 4 and importing.suggest_shrink((3000, 4000), 0.65) == 1)

    print("one section per image")
    for i in (1, 2, 10):
        tifffile.imwrite(TMP / f"sec_s{i}.tif", section_image(seed=i), resolution=(1e4 / 10.0, 1e4 / 10.0),
                         resolutionunit="CENTIMETER")
    from depth_gui import picker
    names = [p.name for p in sorted(TMP.glob("sec_s*.tif"), key=picker.natural_key)]
    check("file names in the order people number them", names == ["sec_s1.tif", "sec_s2.tif", "sec_s10.tif"])
    f = importing.import_image(TMP / "sec_s1.tif", None, one_section=True)
    slide = A.Slide.from_folder(f)
    ov, step = slide.overview("gray", 2000)
    found = A.use_rims(A.find_sections(ov, step, slide.um_per_px))
    one = importing.as_one_section(slide, found)
    r0, c0, r1, c1 = one[0].box
    check("the tissue found is the one section", len(one) == 1 and one[0].number == 1 and r0 < 250 < 350 < r1
          and c0 < 300 < 500 < c1, f"{len(found)} found, box {one[0].box}")
    a_, b_ = A.Section(1, (10, 10, 100, 100), 1.0), A.Section(2, (150, 200, 300, 380), 2.0)
    one = importing.as_one_section(slide, [a_, b_])
    check("several pieces found: one section, the box round them all",
          len(one) == 1 and one[0].box == (10, 10, 300, 380) and abs(one[0].area_mm2 - 3.0) < 1e-9)
    one = importing.as_one_section(slide, [])
    check("nothing found: the whole image", len(one) == 1 and one[0].box == (0, 0, 600, 800))

    print("the picker")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])  # noqa: F841
    d = picker.SlidePicker(None, "open", str(TMP), (), [TMP / "ome.ome.tif", two, TMP / "bf.png"])
    check("a file of two images is listed image by image", d.list.count() == 4)
    check("the channels of the first image, and its nuclear stain to find and place by",
          d.tbl.rowCount() == 3 and d.cmb_reg.currentText() == "DAPI")
    check("the pixel size is asked for (one image does not say it)", not d.row_px.isHidden())
    d.tbl.item(1, 0).setCheckState(Qt.Unchecked)
    d.tbl.item(2, 1).setText("568")
    check("unticked and renamed channels", d.channel_choice() == {"DAPI": "DAPI", "tdTomato": "568"}
          and [d.cmb_reg.itemText(i) for i in range(d.cmb_reg.count())] == ["DAPI", "568"])
    from PySide6.QtWidgets import QMessageBox
    told = []
    QMessageBox.warning = staticmethod(lambda *a, **k: told.append(a[2]))    # the unreadable .nd2 is reported
    d2 = picker.SlidePicker(None, "open", str(TMP), (), [TMP])
    check("an image that cannot be read is reported, not listed", len(told) == 1 and "x.nd2" in told[0])
    listed = [d2.list.item(i).text().split()[0] for i in range(d2.list.count())]
    check("a folder of images: every readable image, in numbered order",
          listed.index("sec_s2.tif") < listed.index("sec_s10.tif") and "x.nd2" not in listed)

    print("one file per channel")
    cf = TMP / "chanfiles"
    cf.mkdir()
    base = section_image(seed=5)
    for i, tag in enumerate(("DAPI", "GFP", "tdTom")):
        tifffile.imwrite(cf / f"slide1_{tag}.tif", (base // (i + 1)).astype(np.uint16), resolution=(1e4 / 2.0, 1e4 / 2.0),
                         resolutionunit="CENTIMETER")
    for i in (1, 2):
        tifffile.imwrite(cf / f"slide_s0{i}.tif", base, resolution=(1e4 / 2.0, 1e4 / 2.0), resolutionunit="CENTIMETER")
    tifffile.imwrite(cf / "odd_DAPI.tif", base)
    tifffile.imwrite(cf / "odd_GFP.tif", base[:300])
    rgb = np.zeros(base.shape + (3,), np.uint8)
    rgb[..., 1] = (base // 256).astype(np.uint8)
    tifffile.imwrite(cf / "col_GFP.tif", rgb, photometric="rgb")
    tifffile.imwrite(cf / "col_DAPI.tif", (base // 256).astype(np.uint8))
    check("the channel part of a name", importing.channel_part("slide1_DAPI.tif") == ("slide1_*", "DAPI")
          and importing.channel_part("b2 488nm.ome.tif") == ("b2 *", "488nm")
          and importing.channel_part("x_Cy5.5_s3.tif") == ("x_*_s3", "Cy5.5")
          and importing.channel_part("slide_s01.tif") is None and importing.channel_part("sec_2024.tif") is None)
    files = sorted(cf.glob("*.tif"), key=picker.natural_key)
    groups, rest = importing.channel_groups(files)
    named = {g.name: list(g.files) for g in groups}
    check("files named alike apart from a channel are grouped; numbered sections are not",
          named.get("slide1") == ["DAPI", "GFP", "tdTom"] and "slide" not in named
          and {p.name for p in rest} == {"slide_s01.tif", "slide_s02.tif"}, str(named))
    g = next(x for x in groups if x.name == "slide1")
    sc, why = importing.check_channel_group(g)
    check("a good group is one image of three channels", sc is not None and sc.channels == ["DAPI", "GFP", "tdTom"]
          and abs(sc.um_per_px - 2.0) < 1e-6, str(why))
    bad = next(x for x in groups if x.name == "odd")
    check("files of different sizes are not one image", importing.check_channel_group(bad)[0] is None)
    out = importing.import_channel_files(g.files, importing.channel_group_folder(g), None,
                                         channels={"DAPI": "DAPI", "tdTom": "568"})
    s = A.Slide.from_folder(out)
    check("imported as one slide: chosen channels, renamed, the files' pixels and pixel size",
          out.name == "slide1_channels_atlas" and sorted(s.channels) == ["568", "DAPI"]
          and np.array_equal(tifffile.imread(out / "stitched_ch568.tif"), (base // 3).astype(np.uint16))
          and abs(s.um_per_px - 2.0) < 1e-4)
    del s                                                       # its files are mapped: let go before writing again
    import gc
    gc.collect()
    stamp = (out / importing.MARK).stat().st_mtime_ns
    again = importing.import_channel_files(g.files, out, None, channels={"DAPI": "DAPI", "tdTom": "568"})
    check("the same import again writes nothing", again == out and (out / importing.MARK).stat().st_mtime_ns == stamp)
    col = next(x for x in groups if x.name == "col")
    sc, why = importing.check_channel_group(col)
    out = importing.import_channel_files(col.files, importing.channel_group_folder(col), 1.0)
    check("a channel saved in color is taken as one channel (its brightest color)", sc is not None and
          np.array_equal(tifffile.imread(out / "stitched_chGFP.tif"), (base // 256).astype(np.uint16)), str(why))
    told = []
    QMessageBox.information = staticmethod(lambda *a, **k: told.append(a[2]))
    d3 = picker.SlidePicker(None, "open", str(cf), (), [cf])
    lines = [d3.list.item(i).text().split()[0] for i in range(d3.list.count())]
    check("the picker lists one image for the channel files, apart for the rest",
          "slide1" in lines and "slide1_DAPI.tif" not in lines and "slide_s01.tif" in lines
          and "odd_DAPI.tif" in lines and len(told) == 1 and "odd" in told[0], str(lines))
    d3.chk_groups.setChecked(False)
    lines = [d3.list.item(i).text().split()[0] for i in range(d3.list.count())]
    check("turned off: every file on its own", "slide1_DAPI.tif" in lines and "slide1" not in lines)
    d3.chk_groups.setChecked(True)
    for i in range(d3.list.count()):
        it = d3.list.item(i)
        it.setCheckState(Qt.Checked if it.text().split()[0] == "slide1" else Qt.Unchecked)
    got = d3.chosen()
    check("opened: one slide of the three channels", len(got) == 1 and got[0].name == "slide1_channels_atlas"
          and len(A.Slide.from_folder(got[0]).channels) == 3, str(got))

    print("a pixel size in place of the file's own")
    pf = TMP / "pxfix"
    pf.mkdir()
    for i in (1, 2):
        tifffile.imwrite(pf / f"im_s{i}.tif", section_image(seed=i), resolution=(1e4 / 1.3, 1e4 / 1.3),
                         resolutionunit="CENTIMETER")
    im1 = pf / "im_s1.tif"
    f = importing.import_image(im1, None)
    mark = importing.read_mark(f)
    when = next(f.glob("stitched_ch*.tif")).stat().st_mtime_ns
    importing.import_image(im1, None)
    check("none given: the file's, marked as before, and not made again", abs(A.Slide.from_folder(f).um_per_px - 1.3) < 1e-4
          and "um_per_px_set" not in mark and next(f.glob("stitched_ch*.tif")).stat().st_mtime_ns == when)
    slide = A.Slide.from_folder(f)
    sec = A.Section(1, (100, 100, 500, 700), 1.0)
    A.save_registration(f / importing.REGISTRATION, slide, [sec], A.DEFAULT_ATLAS)
    importing.import_image(im1, None)
    check("the same pixel size: the registration stays", (f / importing.REGISTRATION).exists())
    held = tifffile.memmap(str(next(f.glob("stitched_ch*.tif"))), mode="r")
    n_files = len(list(f.glob("stitched_ch*")))
    try:
        importing.import_image(im1, None, um_per_px_set=0.65)
        why = ""
    except ValueError as exc:
        why = str(exc)
    if sys.platform == "win32":
        check("open elsewhere: says so, nothing lost", "open in DEPTH" in why and (f / importing.REGISTRATION).exists()
              and len(list(f.glob("stitched_ch*.tif"))) == n_files, why)
    del held, slide
    import gc
    gc.collect()
    importing.import_image(im1, None, um_per_px_set=0.65, shrink=2)
    check("given: it wins over the file's, and shrinking scales it", abs(A.Slide.from_folder(f).um_per_px - 1.3) < 1e-6
          and importing.corrected_px(f) == 0.65)
    importing.import_image(im1, None, um_per_px_set=0.65)
    kept = f / "atlas_registration_at_1.3um.json"
    check("registered at another size: set aside, not deleted", abs(A.Slide.from_folder(f).um_per_px - 0.65) < 1e-6
          and kept.exists() and not (f / importing.REGISTRATION).exists() and not list(f.glob("*.old")))
    files = [im1, pf / "im_s2.tif"]
    d4 = picker.SlidePicker(None, "open", str(pf), (), files)
    t = [d4.list.item(i).text() for i in range(2)]
    check("a corrected image keeps its correction when opened again, the other its file's own",
          "0.65 µm/pixel (file says 1.3)" in t[0] and "(file says" not in t[1] and "1.3 µm/pixel" in t[1]
          and not d4.row_own.isHidden() and d4.row_px.isHidden() and not d4.sp_own.isEnabled(), str(t))
    d4.chk_own.setChecked(True)
    check("ticked: starts from the first image's", abs(d4.sp_own.value() - 0.65) < 1e-9)
    d4.sp_own.setValue(0.5)
    t = [d4.list.item(i).text() for i in range(2)]
    check("both lines show the new size", all("0.5 µm/pixel (file says 1.3)" in x for x in t), str(t))
    A.save_registration(f / importing.REGISTRATION, A.Slide.from_folder(f), [sec], A.DEFAULT_ATLAS)
    gc.collect()
    asked = []
    QMessageBox.question = staticmethod(lambda *a, **k: (asked.append(a[2]), QMessageBox.No)[1])
    d4.accept()
    check("registered at another size: asked first, and No stays in the dialog", len(asked) == 1 and "1 of these slides was"
          in asked[0] and d4.result() != 1, str(asked))
    QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
    d4.accept()
    got = d4.chosen()
    check("opened: both slides at the size given", d4.result() == 1 and len(got) == 2
          and all(abs(A.Slide.from_folder(g_).um_per_px - 0.5) < 1e-6 for g_ in got)
          and (f / "atlas_registration_at_0.65um.json").exists())
    gc.collect()
    d5 = picker.SlidePicker(None, "open", str(pf), (), files)
    d5.chk_own.setChecked(True)
    d5.chk_own.setChecked(False)
    got = d5.chosen()
    check("ticked and unticked: back to the files' own", all(abs(A.Slide.from_folder(g_).um_per_px - 1.3) < 1e-4 for g_ in got)
          and not any(importing.corrected_px(g_) for g_ in got))
    area = TMP / "scan_1" / "area1"
    area.mkdir(parents=True)
    importing._write_channels(area, {"385": section_image(), "473": section_image(seed=1)}, 1.6892, "scan")
    d6 = picker.SlidePicker(None, "open", str(TMP), (), [area.parent])
    check("a scanned area shows its pixel size and can be corrected", d6.list.count() == 1
          and "scanned area, 1.69 µm/pixel, channels 385, 473" in d6.list.item(0).text() and d6.box.isHidden()
          and not d6.row_own.isHidden() and abs(d6.sp_own.value() - 1.6892) < 1e-9,
          d6.list.item(0).text() if d6.list.count() else "")
    reg = area / importing.REGISTRATION
    tifs = {x: (x.stat().st_mtime_ns, x.stat().st_size) for x in area.glob("stitched_ch*.tif")}

    def register(um=None):
        s_ = A.Slide.from_folder(area)
        s_.um_per_px = um or s_.um_per_px
        A.save_registration(reg, s_, [sec], A.DEFAULT_ATLAS)

    def dialog(value=None, on=True):
        d = picker.SlidePicker(None, "open", str(TMP), (), [area.parent])
        if value:
            d.chk_own.setChecked(True)
            d.sp_own.setValue(value)
        elif not on:
            d.chk_own.setChecked(True)
            d.chk_own.setChecked(False)
        return d

    register(1.5)                                               # an older registration, at another size than the files'
    before = reg.read_bytes()
    asked.clear()
    QMessageBox.question = staticmethod(lambda *a, **k: (asked.append(a[2]), QMessageBox.Yes)[1])
    d6.accept()
    check("a scan left alone: not asked about, nothing written", d6.chosen() == [area.resolve()] and not asked
          and reg.read_bytes() == before and not (area / importing.SCAN_PX).exists())
    d = dialog(1.6892)
    d.accept()
    d.chosen()
    check("ticked with the files' own value: nothing written either", not asked and reg.read_bytes() == before
          and not (area / importing.SCAN_PX).exists())
    reg.unlink()
    register()

    from PySide6.QtWidgets import QWidget
    told = []
    QMessageBox.information = staticmethod(lambda *a, **k: told.append(a[2]))
    w = QWidget()
    w.entries = [A.SlideEntry(area, None, [])]
    w.show()
    d = dialog(1.75)
    d.accept()
    check("open in a window: says so and changes nothing", len(told) == 1 and "Close the window" in told[0] and not asked
          and d.result() != 1 and not (area / importing.SCAN_PX).exists() and reg.exists(), str(told))
    w.close()
    w.deleteLater()
    d = dialog(1.75)
    check("its line shows both", "1.75 µm/pixel (file says 1.689), channels 385" in d.list.item(0).text(),
          d.list.item(0).text())
    d.accept()
    d.chosen()
    gc.collect()
    check("a scan corrected: asked, used, its registration kept, the files as they were", len(asked) == 1
          and abs(A.Slide.from_folder(area).um_per_px - 1.75) < 1e-9 and not reg.exists()
          and (area / "atlas_registration_at_1.689um.json").exists()
          and tifs == {x: (x.stat().st_mtime_ns, x.stat().st_size) for x in area.glob("stitched_ch*.tif")}, str(asked))
    register()
    d = dialog()
    d.accept()
    d.chosen()
    check("opened again: the correction and its registration stay, not asked again", len(asked) == 1 and reg.exists()
          and "1.75 µm/pixel (file says 1.689)" in d.list.item(0).text()
          and abs(A.load_registration(reg)[0].um_per_px - 1.75) < 1e-9)
    gc.collect()
    d = dialog(on=False)
    d.accept()
    d.chosen()
    check("unticked: back to the files' own, asked first", len(asked) == 2 and not (area / importing.SCAN_PX).exists()
          and abs(A.Slide.from_folder(area).um_per_px - 1.6892) < 1e-4 and not reg.exists()
          and (area / "atlas_registration_at_1.75um.json").exists())
    importing.set_scan_px(area, 1.75)
    gc.collect()
    for x in area.glob("stitched_ch*.tif"):
        x.unlink()
    importing._write_channels(area, {"385": section_image(), "473": section_image(seed=1)}, 1.75, "scan")
    check("stitched again at the right size: the correction no longer applies", importing.scan_px(area) is None
          and abs(A.Slide.from_folder(area).um_per_px - 1.75) < 1e-4)
    out = importing.import_channel_files(g.files, importing.channel_group_folder(g), None, um_per_px_set=0.9)
    check("one file per channel: the size given", abs(A.Slide.from_folder(out).um_per_px - 0.9) < 1e-6)

    print()
    print("FAILED: " + ", ".join(FAILED) if FAILED else "all passed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    try:
        code = main()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    sys.exit(code)
