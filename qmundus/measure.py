"""Run a command and record time and GPU memory. Usage: python3 measure.py LOG command...
Every output line is stamped in LOG with seconds since start and the command's GPU memory (MiB, sampled every 0.2 s)."""
import subprocess, sys, threading, time, re
log, cmd = open(sys.argv[1], "w"), sys.argv[2:]
now, peak, stop = [0], [0], threading.Event()
t0 = time.time(); p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
def family():
    kids, out = {}, subprocess.run(["ps", "-eo", "pid=,ppid="], capture_output=True, text=True).stdout
    for a, b in (l.split() for l in out.splitlines()): kids.setdefault(int(b), []).append(int(a))
    todo, seen = [p.pid], set()
    while todo: x = todo.pop(); seen.add(x); todo += kids.get(x, [])
    return seen
def sample():
    while not stop.is_set():
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        f = family(); m = sum(int(l.split(",")[1]) for l in r.splitlines() if l.strip() and int(l.split(",")[0]) in f)
        now[0] = m; peak[0] = max(peak[0], m); log.write(f"{time.time()-t0:8.2f} {m:6d} #mem\n"); stop.wait(.15)
threading.Thread(target=sample, daemon=True).start()
buf = b""
while (c := p.stdout.read1(65536)):
    buf += c; *lines, buf = re.split(rb"[\r\n]", buf)
    for l in lines:
        if l.strip(): log.write(f"{time.time()-t0:8.2f} {now[0]:6d} {l.decode(errors='replace')}\n")
if buf.strip(): log.write(f"{time.time()-t0:8.2f} {now[0]:6d} {buf.decode(errors='replace')}\n")
rc = p.wait(); stop.set(); time.sleep(.3)
print(f"exit {rc}, {time.time()-t0:.1f} s, peak {peak[0]} MiB"); sys.exit(rc)
