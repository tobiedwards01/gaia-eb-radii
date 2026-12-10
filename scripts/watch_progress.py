"""Live progress of a running batch, read from the logs (no effect on the runs).

    python scripts/watch_progress.py            # refresh every 15 s, Ctrl-C to quit
    python scripts/watch_progress.py --once

The MCMC bar shows progress towards convergence: chain length / autocorrelation
time as a fraction of the 50 needed. The ETA extrapolates the recent rate.
"""

import argparse
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

LOGS = config.RESULTS / "logs"
MCMC = re.compile(r"MCMC step (\d+) of at most (\d+): length/tau_max = ([\d.]+) \(need (\d+)\), "
                  r"tau change ([\d.na]+)%.*?acceptance ([\d.]+), (\d+) s")
OF = re.compile(r"\[progress\] (.+?) (\d+) of (\d+)")
NAMES = {"1431176943768690816": "CM Dra", "3187988785977092352": "ASAS J0453",
         "2054464556287815168": "V499 Cyg", "3205743218707306112": "3205",
         "1865220153958197504": "1865"}


def bar(frac, width=30):
    frac = max(0.0, min(1.0, frac))
    n = int(round(frac * width))
    return "[" + "#" * n + "-" * (width - n) + f"] {100 * frac:5.1f}%"


def hms(s):
    s = int(s)
    return f"{s // 3600}h{(s % 3600) // 60:02d}m"


def last_run(text):
    """Only the most recent run of an appended log (runs start with '=====')."""
    i = text.rfind("\n===== ")
    return text[i:] if i >= 0 else text


def status(path):
    text = last_run(path.read_text(errors="replace"))
    if "Traceback" in text:
        return "FAILED (see log)"
    if re.search(r"^Outputs in |^Written .*jackknife\.json", text, re.M):
        conv = "CONVERGED" if "CONVERGED" in text else ("NOT converged" if "NOT converged" in text else "")
        return f"done {conv}".strip()
    m = MCMC.findall(text)
    if m:
        step, _, x, need, dtau, acc, sec = m[-1]
        x, need, sec = float(x), float(need), float(sec)
        eta = ""
        if len(m) >= 4 and x < need:
            # time per check interval: median, so pauses (suspended runs) don't count;
            # convergence gained per interval: mean of the last three
            xs = [float(r[2]) for r in m]
            ss = [float(r[6]) for r in m]
            ds = sorted(b - a for a, b in zip(ss, ss[1:]))
            dx = (xs[-1] - xs[-4]) / 3
            if dx > 0:
                eta = f", ETA ~{hms((need - x) / dx * ds[len(ds) // 2])}"
        return (f"MCMC {bar(x / need)}  step {int(step):,}, tau change {dtau}%"
                f", running {hms(sec)}{eta}")
    p = [l for l in text.splitlines() if l.startswith("[progress]")]
    if p:
        o = OF.search(p[-1])
        if o:
            return f"{o.group(1)} {bar(int(o.group(2)) / int(o.group(3)))}"
        return p[-1][11:80]
    return "starting"


def show():
    rows = []
    for f in sorted(LOGS.glob("*_*.log")):
        sid, step = f.stem.rsplit("_", 1)
        if not sid.isdigit():
            continue
        rows.append((f"{NAMES.get(sid, sid)} {step}", status(f)))
    out = [time.strftime("%H:%M:%S") + f"  progress from {LOGS}", ""]
    out += [f"  {a:22s} {b}" for a, b in rows] or ["  (no logs yet)"]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--every", type=float, default=15)
    a = ap.parse_args()
    if a.once:
        print(show())
        return
    try:
        while True:
            print("\033[2J\033[H" + show(), flush=True)
            time.sleep(a.every)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
