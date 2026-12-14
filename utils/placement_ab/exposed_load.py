"""Exposed load under batching: per-request gpu_stall double-counts a step
shared by several loading prefills. Group requests by the batched load they
took part in (kvpilot_load_time reports one line per load, ids joined by '+')
and count each step's stall once."""
import gzip, re, sys, collections

path = sys.argv[1]
op = gzip.open if path.endswith(".gz") else open
stall, steps, dram, hit, prompt = {}, {}, {}, {}, {}
groups = []
for line in op(path, "rt", errors="ignore"):
    if "KVPilot prefill req=" in line:
        m = re.search(r"req=(\S+) line=(-?\d+) prompt=(\d+) new=(\d+) hit=(\d+) "
                      r"dram=(\d+) e2e=([\d.]+)ms waits=(\d+) steps=(\d+) "
                      r"gpu_stall=([\d.]+)ms", line)
        if m:
            r = m.group(1)
            prompt[r], hit[r], dram[r] = int(m.group(3)), int(m.group(5)), int(m.group(6))
            steps[r], stall[r] = int(m.group(9)), float(m.group(10))
    elif "KVPilot load req=" in line and "+" in line.split("req=")[1].split()[0]:
        groups.append(line.split("req=")[1].split()[0].split("+"))

seen, total, naive, shared = set(), 0.0, 0.0, collections.Counter()
for g in groups:
    g = [r for r in g if r in stall]
    if not g or any(r in seen for r in g):
        continue
    seen.update(g)
    shared[len(g)] += 1
    total += max(stall[r] for r in g)
for r in stall:
    naive += stall[r]
    if r not in seen:
        total += stall[r]
print(f"requests with a record : {len(stall)}")
print(f"  of them in a shared load step: {len(seen)}")
print(f"  loads by batch size  : {dict(sorted(shared.items()))}")
print(f"exposed load, summed per request : {naive / 1e3:8.2f} s  (double counts)")
print(f"exposed load, once per load step : {total / 1e3:8.2f} s")
print(f"mean per request, deduped        : {total / max(len(stall), 1):8.2f} ms")
tp = sum(prompt.values())
print(f"prompt tokens: HBM {sum(hit.values()) / tp:.1%}  loaded {sum(dram.values()) / tp:.1%}"
      f"  recomputed {1 - (sum(hit.values()) + sum(dram.values())) / tp:.1%}")
print(f"multi-step prefills: {sum(1 for r in steps if steps[r] > 1)}")
