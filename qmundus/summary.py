"""Time and peak GPU memory per step, from the logs of measure.py. Usage: summary.py LOGDIR"""
import re, sys
from pathlib import Path
d = Path(sys.argv[1]); rows = []; total = peak = 0
for f, name in (("1_rewrite", "Prepare the prompt (Qwen3 4-bit)"), ("2_panorama", "Panorama (iris-360 4-bit)"), ("3_world", "3D scene")):
    if not (d / f"{f}.log").exists(): continue  # the panorama was given
    L = [(float(a), int(b), c) for a, b, c in (l.split(None, 2) for l in (d / f"{f}.log").read_text().splitlines() if len(l.split(None, 2)) == 3)]
    t, m = L[-1][0], max(x[1] for x in L); total += t; peak = max(peak, m); rows.append((name, t, m))
    text = "\n".join(x[2] for x in L)
    for pat, label in ((r"loaded in ([\d.]+) s", "load"), (r"wrote \d+ tokens in ([\d.]+) s", "write"), (r"encode_prompt completed in ([\d.]+) ?(m?s)", "read text"),
                       (r"sample completed in ([\d.]+) ?(m?s)", "image steps"), (r"vae_decode completed in ([\d.]+) ?(m?s)", "to pixels"),
                       (r"depth model read \(([\d.]+) s\)", "load depth model"), (r"geometry read .*\(([\d.]+) s\)", "distances"), (r"splats laid out \(([\d.]+) s\)", "splats (with refit)")):
        g = re.search(pat, text)
        if g: rows.append(("   " + label, float(g[1]) / (1000 if g.lastindex > 1 and g[2] == "ms" else 1), None))
    # the shots: from the end of the first refit until their own last line
    a, b = ([x[0] for x in L if re.search(w, x[2])] for w in (r"splats laid out", r"shots: .* in total"))
    if a and b: rows.append(("   imagine shots (with refit)", b[0] - a[0], max(x[1] for x in L if a[0] <= x[0] <= b[0])))
rows.append(("TOTAL (loading included)", total, peak))
out = f"{'step':32} {'time':>8} {'peak GPU':>11}\n" + "\n".join(f"{n:32} {t:6.1f} s " + (f"{m:7d} MiB" if m else "") for n, t, m in rows)
print(out); (d / "summary.txt").write_text(out + "\n")
