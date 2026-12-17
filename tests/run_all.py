"""Run every test suite (tests/test_*.py), each in a process of its own, and say which passed.

Each suite is a script that exits non-zero when one of its checks fails. This runs them one after
another with a time limit each, prints a table, writes it to GitHub's run page too when run there
(the tests workflow, on Linux and macOS), and exits 1 if any failed.

    python tests/run_all.py                      # every suite
    python tests/run_all.py test_atlas test_depth  # some
    python tests/run_all.py --timeout 1800       # seconds per suite (default 2400)
"""
from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="*", help="suites to run (test_atlas or test_atlas.py); all when none")
    ap.add_argument("--timeout", type=float, default=2400.0, help="seconds a suite may take")
    args = ap.parse_args()
    suites = sorted(HERE.glob("test_*.py"))
    if args.names:
        want = {n if n.endswith(".py") else n + ".py" for n in args.names}
        suites = [s for s in suites if s.name in want]
        missing = want - {s.name for s in suites}
        if missing:
            print("no such suite: " + ", ".join(sorted(missing)))
            return 2
    env = dict(os.environ, QT_QPA_PLATFORM=os.environ.get("QT_QPA_PLATFORM", "offscreen"),
               PYTHONUNBUFFERED="1", PYTHONFAULTHANDLER="1", PYTHONPATH=os.pathsep.join(filter(None, [str(HERE.parent),
                                                                              os.environ.get("PYTHONPATH", "")])))
    logs = HERE.parent / "test-logs"
    logs.mkdir(exist_ok=True)
    rows = []
    for s in suites:
        t = time.time()
        log = logs / (s.stem + ".log")
        print(f"::group::{s.name}" if os.environ.get("GITHUB_ACTIONS") else f"== {s.name}", flush=True)
        with open(log, "w", encoding="utf-8", errors="replace") as f:
            try:
                p = subprocess.run([sys.executable, str(s)], cwd=str(HERE.parent), env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                   timeout=args.timeout)
                out, code = p.stdout, p.returncode
            except subprocess.TimeoutExpired as exc:
                out = (exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else exc.stdout) or ""
                code = "timeout"
            f.write(out)
        sys.stdout.write(out[-20000:])                     # the end of it on the console (all of it in the log)
        if os.environ.get("GITHUB_ACTIONS"):
            print("::endgroup::")
        failed = [ln.strip() for ln in out.splitlines() if ln.lstrip().startswith("FAIL")][:5]
        result = "passed" if code == 0 else ("timed out" if code == "timeout" else f"FAILED (exit {code})")
        rows.append((s.stem, result, time.time() - t, failed))
        print(f"   {s.stem}: {result} in {time.time() - t:.0f} s", flush=True)
    bad = [r for r in rows if r[1] != "passed"]
    head = (f"DEPTH tests on {platform.system()} {platform.machine()}, Python {platform.python_version()}: "
            f"{len(rows) - len(bad)} of {len(rows)} suites passed")
    table = ["| suite | result | time | first failures |", "|---|---|---|---|"]
    for name, result, secs, failed in rows:
        why = "<br>".join(x.replace("|", "\\|")[:160] for x in failed)
        table.append(f"| {name} | {'✅' if result == 'passed' else '❌'} {result} | {secs:.0f} s | {why} |")
    print("\n" + head)                                     # (plain on the console: a Windows one has no ✅)
    for name, result, secs, failed in rows:
        print(f"  {name:32s} {result:20s} {secs:6.0f} s  " + "; ".join(failed)[:160])
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(f"### {head}\n\n" + "\n".join(table) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
