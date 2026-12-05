#!/usr/bin/env python3
"""Pull completed 4th-RPM noqueue runs (30 total) from all 3 GPU machines
into paper-figure/Eval-EXP1-batch1-all/raw/ and report progress."""
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
HOSTS = (
    ("Taiji-GPU", "q30 (10)"),
    ("Taiji-GPU-2", "q36f8 (9)"),
    ("Taiji-GPU-3", "q38 (10) + q36f8-lru (1)"),
)

RPM4_ITEMS = [
    (ds, m, rpm, arm)
    for ds, m, rpm in (
        ("swe", "q36f8", "700"),
        ("tracelab", "q36f8", "330"),
        ("swe", "q30", "420"),
        ("swe", "q38", "420"),
        ("tracelab", "q38", "160"),
        ("tracelab", "q30", "130"),
    )
    for arm in ("lru", "ca", "strata", "belady", "exclb")
]


def ssh(host, cmd):
    r = subprocess.run(["ssh", "-o", "ConnectTimeout=10", host, cmd], capture_output=True, text=True)
    return r.returncode, r.stdout


def arm_dir_name(arm):
    return "strata-bs1-noqueue" if arm == "strata" else f"{arm}-noqueue"


def pull_one(host, ds, model, rpm, arm_dir):
    dst = RAW / ds / model / rpm / arm_dir
    if (dst / "prefill-0.log.gz").exists() and (dst / "benchmark.log").exists():
        return False
    dst.mkdir(parents=True, exist_ok=True)
    remote = f"/root/kvpilot/paper-figure/Eval-EXP1-new/raw-rpm/{ds}/{model}/{rpm}/{arm_dir}"
    p1 = subprocess.Popen(["ssh", host, f"tar -C {remote} -cf - ."], stdout=subprocess.PIPE)
    p2 = subprocess.Popen(["tar", "-C", str(dst), "-xf", "-"], stdin=p1.stdout)
    p1.stdout.close()
    rc2, rc1 = p2.wait(), p1.wait()
    if rc1 != 0 or rc2 != 0:
        print(f"  [WARN] pull failed for {host}:{ds}/{model}/{rpm}/{arm_dir} (rc={rc1},{rc2})")
        return False
    return True


def main():
    pulled = []
    for host, desc in HOSTS:
        rc, out = ssh(
            host,
            "echo '---DONE---'; cat /tmp/bs1_rpm4_done.txt 2>/dev/null || true; "
            "echo '---CUR---'; grep -E '>>> START|<<< DONE|ALL BS1' /tmp/bs1_rpm4.log 2>/dev/null | tail -n 3; "
            "echo '---PROCS---'; pgrep -af 'run_bs1_rpm4' || true",
        )
        if rc != 0:
            print(f"[{host}] SSH FAILED (rc={rc})")
            continue
        sec, cur = {}, None
        for line in out.splitlines():
            if line.startswith("---") and line.endswith("---"):
                cur = line.strip("-")
                sec[cur] = []
            elif cur is not None:
                sec[cur].append(line)

        done = [l.strip() for l in sec.get("DONE", []) if l.strip()]
        for item in done:
            parts = item.split()
            if len(parts) != 4:
                continue
            ds, model, rpm, arm = parts
            adir = arm_dir_name(arm)
            if pull_one(host, ds, model, rpm, adir):
                pulled.append(f"{ds}/{model}/{rpm}/{adir} ({host})")

        print(f"=== {host} [{desc}]: done={len(done)} ===")
        for l in sec.get("CUR", []):
            print(f"  {l}")
        if not sec.get("PROCS"):
            print("  [INFO] No active run_bs1_rpm4 process")

    local_done = sum(
        1 for ds, m, r, a in RPM4_ITEMS
        if (RAW / ds / m / r / arm_dir_name(a) / "prefill-0.log.gz").exists()
    )
    print(f"\nLocal archive total: {local_done}/30")
    if pulled:
        print(f"Newly pulled ({len(pulled)}):")
        for p in pulled:
            print(f"  + {p}")


if __name__ == "__main__":
    main()
