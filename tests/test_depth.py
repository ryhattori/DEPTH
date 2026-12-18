"""DEPTH's own checks: the series rules, the model download, and (with the network installed) a placement.

    python tests/test_depth.py [RELEASE_FOLDER]

RELEASE_FOLDER: a local copy of a model release (release/model-v<version>), to test installing from it.
"""
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import depth_registration as D  # noqa: E402
from depth_registration import models as MD  # noqa: E402
from depth_registration.place import rule_planes  # noqa: E402

FAILURES = []


def check(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  {detail}" if not cond else ""))
    if not cond:
        FAILURES.append(label)


print("== the series rules ==")
rng = np.random.default_rng(0)
nr = np.arange(1, 31, dtype=float)
ap = 1500.0 + 100.0 * nr + rng.normal(0, 40, nr.size)
ap[[4, 17]] += [1500.0, -1200.0]                                      # two misread sections
planes = np.column_stack([ap, rng.normal(2.0, 0.5, nr.size), rng.normal(-1.0, 0.5, nr.size)])
planes[3, 1] = 25.0                                                   # one wild tilt
out = rule_planes(planes, nr)
check("AP on a straight line through the numbers, the misread ones ignored",
      np.abs(out[:, 0] - (1500.0 + 100.0 * nr)).max() < 60.0, f"{np.abs(out[:, 0] - (1500 + 100 * nr)).max():.0f}")
check("one tilt pair for the series, a wild one ignored",
      np.ptp(out[:, 1]) == 0 and abs(out[0, 1] - 2.0) < 0.4 and abs(out[0, 2] + 1.0) < 0.4)
out = rule_planes(planes, nr, spacing_um=120.0)
check("a known spacing fixes the slope", abs(np.diff(out[:, 0]).mean() - 120.0) < 1e-6)
few = planes.copy()
few[:5, 0] = 6000.0 - 200.0 * nr[:5]                                  # the first 5 of 30 read far the wrong way
check("not told, the robust line follows the majority", np.diff(rule_planes(few, nr)[:, 0]).mean() > 80)
rev = planes.copy()
rev[:8, 0] = 6000.0 - 200.0 * nr[:8]                                  # 8 of 30: enough to turn the line round
told = rule_planes(rev, nr, direction=1)
check("told the direction, the line runs that way however many are misread",
      np.diff(told[:, 0]).min() > 0 and abs(np.diff(told[:, 0]).mean() - 100.0) < 10,
      f"{np.diff(told[:, 0]).mean():.1f}")
told_back = rule_planes(planes, nr, direction=-1, spacing_um=100.0)
check("told the other way with a spacing, it runs the other way", math.isclose(np.diff(told_back[:, 0]).mean(), -100.0))

print("\n== the model files ==")
root = Path(tempfile.mkdtemp(prefix="depth_test_"))
os.environ["DEPTH_MODELS"] = str(root / "models")
from depth_registration import models as DM  # noqa: E402
check("an empty folder holds no model", not D.model_installed(root / "models"))
if DM._complete(DM.bundled_dir()):                                  # the repository's own copy of the model files
    check("with nothing installed, the package's own copy is installed (checksums matched)", D.model_installed()
          and DM._complete(D.models_dir()))
    shutil.rmtree(D.models_dir())
release = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "release" / \
    f"model-v{D.MODEL_VERSION}"
if not release.is_dir() and DM._complete(DM.bundled_dir()):
    release = DM.bundled_dir()
if release.is_dir():
    seen = []
    folder = D.download_model(lambda a, b: seen.append((a, b)), base_url=str(release))
    check("installed from a local copy of the release, checksums matched", D.model_installed()
          and folder == D.models_dir() and seen[-1][0] == seen[-1][1] == D.download_size())
    bad = root / "bad"
    bad.mkdir()
    for f in release.iterdir():
        shutil.copy(f, bad / f.name)
    with open(bad / "masks_25.npz", "r+b") as fh:                      # one byte changed
        fh.seek(100)
        b = fh.read(1)
        fh.seek(100)
        fh.write(bytes([b[0] ^ 1]))
    (D.models_dir() / "masks_25.npz").unlink()
    try:
        D.download_model(base_url=str(bad))
        refused = False
    except RuntimeError:
        refused = True
    check("a file whose checksum does not match is refused", refused and not D.model_installed(D.models_dir()))
    D.download_model(base_url=str(release))
    calls = [0]
    part = D.models_dir() / "stage_a.onnx"
    part.unlink()
    try:
        D.download_model(cancelled=lambda: (calls.__setitem__(0, calls[0] + 1), calls[0] > 3)[1],
                         base_url=str(release))
        stopped = False
    except D.DownloadCancelled:
        stopped = True
    have = (D.models_dir() / "stage_a.onnx.part").stat().st_size
    D.download_model(base_url=str(release))
    check("canceled, then resumed from where it stopped", stopped and 0 < have < MD.FILES["stage_a.onnx"][0]
          and D.model_installed(), str(have))
else:
    print(f"  skipped: no local release at {release}")

print("\n== the atlas masks, shared ==")
packed = Path.home() / ".depth" / "models" / MD.MODEL_VERSION / "masks_25.npz"
if packed.exists():
    from depth_registration import place as PL
    mroot = Path(tempfile.mkdtemp(prefix="depth_masks_"))
    shutil.copy2(packed, mroot / "masks_25.npz")
    z = np.load(mroot / "masks_25.npz")
    shp = tuple(int(v) for v in z["shape"])
    want = {k: np.unpackbits(z[k])[:int(np.prod(shp))].reshape(shp).astype(bool) for k in ("brain", "olfactory")}
    first = PL._padded_masks(mroot / "masks_25.npz")
    check("the masks as packed, to the voxel", all(np.array_equal(first[k], want[k]) for k in want))
    check("each kept once, padded, beside the packed file",
          all((mroot / f"masks_25.padded_{k}.npy").exists() for k in want))
    again = PL._padded_masks(mroot / "masks_25.npz")
    def on_file(a):
        while a is not None and not isinstance(a, np.memmap):
            a = a.base
        return a is not None
    mapped = all(not again[k].flags.writeable and on_file(PL._PADDED[id(again[k])][1]) for k in want)
    check("read again: the kept copies mapped, read-only", mapped)
    rng = np.random.default_rng(0)
    pts = rng.uniform(-200.0, 25.0 * np.array(shp) + 200.0, (20000, 3))       # inside, at the border and outside
    old = np.pad(want["brain"], 1).ravel()[np.clip(np.floor(pts / 25.0).astype(np.int64) + 1, 0,
                                                   np.array(shp) + 1) @ np.array([(shp[1] + 2) * (shp[2] + 2),
                                                                                  shp[2] + 2, 1])]
    check("looked up as before", np.array_equal(PL._lookup(again["brain"], pts), old))
    ro = Path(tempfile.mkdtemp(prefix="depth_masks_ro_"))
    shutil.copy2(packed, ro / "masks_25.npz")
    real_save, PL.np.save = PL.np.save, lambda *a, **k: (_ for _ in ()).throw(PermissionError("read-only"))
    try:
        held = PL._padded_masks(ro / "masks_25.npz")
    finally:
        PL.np.save = real_save
    check("a folder not to be written in: held in memory instead, the same",
          all(np.array_equal(held[k], want[k]) for k in want) and not any(ro.glob("*.npy")))
    del first, again, held
    PL._PADDED.clear()
    shutil.rmtree(mroot, ignore_errors=True)
    shutil.rmtree(ro, ignore_errors=True)
else:
    print(f"  skipped: no masks at {packed}")

print("\n== a placement (needs the network) ==")
if not D.model_installed(D.models_dir()):
    print("  skipped: the network is not installed")
else:
    yy, xx = np.mgrid[0:600, 0:800].astype(float)                    # a blob, not a brain: a smoke test only
    blob = (((xx - 400) / 330) ** 2 + ((yy - 300) / 230) ** 2 <= 1).astype(np.float32) * 200.0
    res = D.place_images({1: blob, 2: blob, 3: blob}, um_per_px=15.0)
    s = res["slices"]
    check("every image placed, with a 9-number anchoring, pieces and the model's checksum",
          len(s) == 3 and all(len(x["anchoring"]) == 9 and np.all(np.isfinite(x["anchoring"])) and x["pieces"]
                              for x in s) and res["depth"]["stage_a_sha256"] == MD.FILES["stage_a.onnx"][1])
    import json
    import pickle
    imgs = {1: blob, 2: np.roll(blob, 40, 1), 3: np.roll(blob, -30, 0), 4: blob[::-1].copy()}
    whole = D.place_images(imgs, um_per_px=15.0, direction=1)
    readings = {n: pickle.loads(pickle.dumps(D.read_image(im, 15.0))) for n, im in imgs.items()}
    two = D.place_readings(readings, direction=1)
    check("read_image + place_readings (readings pickled and back) = place_images, to the last bit",
          json.dumps(two, sort_keys=True) == json.dumps(whole, sort_keys=True))
    bad = dict(readings)
    bad[2] = {**bad[2], "depth": {**bad[2]["depth"], "version": "0.0.0"}}
    try:
        D.place_readings(bad)
        refused = False
    except ValueError:
        refused = True
    check("a reading made by another DEPTH version is refused", refused)
    if DM._complete(DM.bundled_dir()):
        # A fresh install: nothing in the models folder yet, and read_image() called first, with no
        # model_installed() before it - it installs the package's own weights itself (17 Dec 2026, a user's report).
        import subprocess
        fresh = Path(tempfile.mkdtemp(prefix="depth_fresh_models_"))
        code = ("import numpy as np, depth_registration as D\n"
                "yy, xx = np.mgrid[0:600, 0:800].astype(float)\n"
                "blob = (((xx - 400) / 330) ** 2 + ((yy - 300) / 230) ** 2 <= 1).astype(np.float32) * 200.0\n"
                "r = D.read_image(blob, 15.0)\n"
                "print('read', D.models_dir(), sorted(r)[:2])\n")
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           env={**os.environ, "DEPTH_MODELS": str(fresh),
                                "PYTHONPATH": str(Path(__file__).resolve().parent.parent)})
        check("read_image() on a fresh install, before anything else: the bundled weights installed first",
              r.returncode == 0 and DM._complete(fresh / MD.MODEL_VERSION), (r.stdout + r.stderr)[-400:])
        shutil.rmtree(fresh, ignore_errors=True)
    tiny = {1: blob, 2: blob, 3: blob}                               # read at a pixel size far too small: no tissue
    s = D.place_images(tiny, um_per_px={1: 15.0, 2: 0.2, 3: 0.01})["slices"]
    check("an image with no tissue at its pixel size placed unsure, its series with it",
          len(s) == 3 and s[1]["unsure"] and s[2]["unsure"] and all(np.all(np.isfinite(x["anchoring"])) for x in s))

    print("\n== devices and worker processes ==")
    import subprocess
    from PIL import Image
    from depth_registration import device as DV
    from depth_registration import place as PLD
    check("device cpu resolves to cpu, auto to cpu or cuda", DV.resolve("cpu") == "cpu" and DV.resolve("auto") in ("cpu", "cuda"))
    try:
        DV.resolve("gpu0")
        refused = False
    except ValueError:
        refused = True
    check("an unknown device is refused", refused)
    fdir = Path(tempfile.mkdtemp(prefix="depth_folder_"))
    for n, im in enumerate([blob, np.roll(blob, 40, 1), np.roll(blob, -30, 0), blob[::-1], np.roll(blob, 25, 0),
                            np.roll(blob, -45, 1), blob[:, ::-1], np.roll(blob, 10, 1)]):
        Image.fromarray(np.ascontiguousarray(im).astype(np.uint8)).save(fdir / f"blob_s{n + 1:03d}.png")
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent.parent), "DEPTH_MODELS": str(MD.models_root())}

    def cli(*extra):
        out = fdir / "out.json"
        r = subprocess.run([sys.executable, "-m", "depth_registration", str(fdir), "--out", str(out), "--um-per-px", "15",
                            *extra], env=env, capture_output=True, text=True)
        if r.returncode:
            print(r.stderr[-800:])
            return None
        return json.loads(out.read_text())

    # At the same threads per process: on Apple chips the network's sums depend on how many threads share them, so
    # one worker at 3 threads and two at 1 each differ there (17 Dec 2026, the tests on macOS); on x86 they do not.
    one, twop = cli("--workers", "1", "--threads", "1"), cli("--workers", "2", "--threads", "1")
    def differs(a, b, path=""):
        """Where two JSON results first differ (the check's detail)."""
        if isinstance(a, dict) and isinstance(b, dict):
            return next((d for k in a if (d := differs(a[k], b.get(k), f"{path}.{k}"))), "" if a.keys() == b.keys() else f"{path}: keys")
        if isinstance(a, list) and isinstance(b, list):
            return next((d for i, (p, q) in enumerate(zip(a, b)) if (d := differs(p, q, f"{path}[{i}]"))),
                        "" if len(a) == len(b) else f"{path}: lengths")
        return "" if a == b else f"{path}: {a!r} / {b!r}"[:300]

    check("a folder in two worker processes = in one (at the same threads each), to the last bit; the device recorded",
          one is not None and one == twop and one["depth"]["device"] == "cpu" and len(one["slices"]) == 8,
          "" if one is None or twop is None else differs(one, twop))
    try:
        import onnx
    except ImportError:
        onnx = None
    if onnx is None:
        print("  skipped: the float copy of the network (the onnx package is not installed)")
    else:
        import onnxruntime as ort
        f32 = DV.float_graph(D.models_dir() / "stage_a.onnx")
        ops = {n.op_type for n in onnx.load(str(f32)).graph.node}
        canvas, cmask, _ = PLD.to_canvas(PLD.to_fluor(blob), 15.0)
        x = ((np.clip(canvas / (np.percentile(canvas[cmask], 99.5) + 1e-6), 0, 1) - 0.25) / 0.25).astype(np.float32)[None, None]
        a = ort.InferenceSession(str(D.models_dir() / "stage_a.onnx"), providers=["CPUExecutionProvider"]).run(["ccf"], {"image": x})[0][0]
        b = ort.InferenceSession(str(f32), providers=["CPUExecutionProvider"]).run(["ccf"], {"image": x})[0][0]
        cells = cmask.reshape(PLD.SIZE // PLD.STRIDE, PLD.STRIDE, -1, PLD.STRIDE).mean(axis=(1, 3)) >= 0.5
        dd = float(np.median(np.linalg.norm(a - b, axis=0)[cells]))
        check("the float copy of the network: no 8-bit operators, its coordinates near the shipped file's (a blob: median under 200 um; ~6 um on brain sections)",
              not ops & {"DynamicQuantizeLinear", "MatMulInteger"} and dd < 200.0, f"{dd:.1f} um")
    if DV.cuda_available():
        g1, g2 = cli("--device", "cuda", "--workers", "1"), cli("--device", "cuda", "--workers", "2")
        check("on the GPU: every image placed, the device recorded, two worker processes = one",
              g1 is not None and g1 == g2 and g1["depth"]["device"] == "cuda"
              and all(np.all(np.isfinite(s["anchoring"])) for s in g1["slices"]))
        ov = np.where(np.add.outer(np.arange(120), np.arange(300)) % 150 < 60, 3000.0, 300.0).astype(np.float32)
        if (D.models_dir() / "slide_seg.onnx").exists():
            from depth_registration import slides as DSG
            sg = DSG.section_map(ov, 25.0, device="cuda")
            check("section_map on the GPU keeps the overview's shape", sg.shape == ov.shape and sg.dtype == np.int16)
    else:
        print("  skipped: the GPU checks (no usable CUDA provider: " + str(DV._try_cuda(DV._ort())) + ")")
    shutil.rmtree(fdir, ignore_errors=True)

shutil.rmtree(root, ignore_errors=True)

print("== grouping a slide's pieces (slides.instances) ==")
from depth_registration import slides as DS  # noqa: E402
pred = np.full((4, 120, 300), -10.0, np.float32)                    # tissue logit, center logit, offsets
yy, xx = np.mgrid[0:120, 0:300].astype(np.float32)
for c0, c1, cy, cx in ((20, 60, 60, 80), (100, 140, 60, 80), (220, 270, 60, 245)):
    pred[0, 40:80, c0:c1] = 10.0                                    # three pieces; the first two vote for one center
    pred[2, 40:80, c0:c1] = (cy - yy[40:80, c0:c1]) / DS.OFFSET_SCALE
    pred[3, 40:80, c0:c1] = (cx - xx[40:80, c0:c1]) / DS.OFFSET_SCALE
pred[1, 60, 80] = pred[1, 60, 245] = 10.0
sec = DS.instances(pred)
check("two pieces voting for one center are one section, a third apart another",
      sec[60, 40] == sec[60, 120] >= 0 and sec[60, 245] >= 0 and sec[60, 245] != sec[60, 40] and sec.max() == 1,
      str(np.unique(sec)))
one = pred.copy()
one[0, :, 200:] = -10.0                                              # only the two pieces voting for one center
sec = DS.instances(one)
check("a slide with a single section", sec[60, 40] == sec[60, 120] == 0 and sec.max() == 0, str(np.unique(sec)))
row = np.full((4, 120, 300), -10.0, np.float32)                     # three rounded sections touching in a row
near = np.argmin([(xx - cx) ** 2 for cx in (60, 140, 220)], 0)       # (one piece of tissue)
for k, cx in enumerate((60, 140, 220)):
    m = (near == k) & ((xx - cx) ** 2 / 42.0 ** 2 + (yy - 60) ** 2 / 30.0 ** 2 <= 1)
    row[0][m] = 10.0
    row[2][m] = (60 - yy[m]) / DS.OFFSET_SCALE
    row[3][m] = (cx - xx[m]) / DS.OFFSET_SCALE
    row[1, 60, cx] = 10.0
sec = DS.instances(row)
check("three sections touching in a row stay three", sec.max() == 2 and len({sec[60, 40], sec[60, 140], sec[60, 240]}) == 3,
      str(np.unique(sec)))
if (D.models_dir() / "slide_seg.onnx").exists():
    sm = DS.section_map(np.where((pred[0] > 0), 3000.0, 300.0).astype(np.float32), 25.0)
    check("section_map runs on an overview and keeps its shape", sm.shape == (120, 300) and sm.dtype == np.int16)
print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)}")
    for f in FAILURES:
        print("  -", f)
    sys.exit(1)
print("all passed")
