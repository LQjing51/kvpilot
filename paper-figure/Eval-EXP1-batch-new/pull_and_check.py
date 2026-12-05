#!/usr/bin/env python3
"""Pull newly completed Phase-1 and Phase-2 runs from all 3 GPU machines
into paper-figure/Eval-EXP1-batch-new/raw/ and print a concise status report."""
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
HOSTS = (
    ("Taiji-GPU", "q1", "/tmp/batch_new_q1.log", "/tmp/batch_new_p2_Taiji-GPU.log"),
    ("Taiji-GPU-2", "q2", "/tmp/batch_new_q2.log", "/tmp/batch_new_p2_Taiji-GPU-2.log"),
)


def ssh(host, cmd):
    r = subprocess.run(["ssh", "-o", "ConnectTimeout=10", host, cmd], capture_output=True, text=True)
    return r.returncode, r.stdout


def pull_one(host, ds, model, rpm, arm_dir):
    dst = RAW / ds / model / rpm / arm_dir
    if (dst / "prefill-0.log.gz").exists() and (dst / "benchmark.log").exists():
        return False
    dst.mkdir(parents=True, exist_ok=True)
    remote_dir = f"/root/kvpilot/paper-figure/Eval-EXP1-new/raw-rpm/{ds}/{model}/{rpm}/{arm_dir}"
    p1 = subprocess.Popen(["ssh", host, f"tar -C {remote_dir} -cf - ."], stdout=subprocess.PIPE)
    p2 = subprocess.Popen(["tar", "-C", str(dst), "-xf", "-"], stdin=p1.stdout)
    p1.stdout.close()
    rc2 = p2.wait()
    rc1 = p1.wait()
    if rc1 != 0 or rc2 != 0:
        print(f"  [WARN] pull failed for {host}:{ds}/{model}/{rpm}/{arm_dir} (rc={rc1},{rc2})")
        return False
    return True


def main():
    pulled = []
    for host, qtag, log1, log2 in HOSTS:
        rc, out = ssh(
            host,
            f"echo '---P1_DONE---'; cat /tmp/batch_new_done.txt 2>/dev/null || true; "
            f"echo '---P2_DONE---'; cat /tmp/batch_new_p2_done.txt 2>/dev/null || true; "
            f"echo '---P1_CUR---'; grep -E '>>> START|<<< DONE|ALL QUEUE' {log1} 2>/dev/null | tail -n 3; "
            f"echo '---P2_CUR---'; grep -E 'Waiting|Starting|>>> START|<<< DONE|ALL PHASE' {log2} 2>/dev/null | tail -n 3; "
            f"echo '---PROCS---'; pgrep -af 'run_batch_new' || true",
        )
        if rc != 0:
            print(f"[{host}] SSH FAILED (rc={rc})")
            continue
        sections = {}
        cur = None
        for line in out.splitlines():
            if line.startswith("---") and line.endswith("---"):
                cur = line.strip("-")
                sections[cur] = []
            elif cur is not None:
                sections[cur].append(line)

        p1_done = [l.strip() for l in sections.get("P1_DONE", []) if l.strip()]
        p2_done = [l.strip() for l in sections.get("P2_DONE", []) if l.strip()]
        for item in p1_done:
            ds, model, rpm, arm = item.split()
            arm_dir = f"{arm}-noqueue"
            if pull_one(host, ds, model, rpm, arm_dir):
                pulled.append(f"{ds}/{model}/{rpm}/{arm_dir} (from {host})")
        for item in p2_done:
            ds, model, rpm, arm = item.split()
            arm_dir = f"{arm}-b-noqueue"
            if pull_one(host, ds, model, rpm, arm_dir):
                pulled.append(f"{ds}/{model}/{rpm}/{arm_dir} (from {host})")

        print(f"=== {host} ({qtag}): P1 done={len(p1_done)}, P2 done={len(p2_done)} ===")
        for l in sections.get("P1_CUR", []):
            print(f"  P1: {l}")
        for l in sections.get("P2_CUR", []):
            print(f"  P2: {l}")
        procs = sections.get("PROCS", [])
        if not procs:
            print("  [INFO] No active run_batch_new processes")

    print(f"\nNewly pulled this check ({len(pulled)}):")
    for p in pulled:
        print(f"  + {p}")

    # Local archive counts
    p1_local = sum(
        1 for ds in ("swe", "tracelab") for m in ("q30", "q36f8", "q38")
        for r in ("100", "300", "500") for a in ("stratat-noqueue", "cab-noqueue", "exclbb-noqueue")
        if (RAW / ds / m / r / a / "prefill-0.log.gz").exists()
    )
    p2_local = sum(
        1 for ds in ("swe", "tracelab") for m in ("q30", "q36f8", "q38")
        for r in ("100", "300", "500") for a in ("lru-b-noqueue", "belady-b-noqueue")
        if (RAW / ds / m / r / a / "prefill-0.log.gz").exists()
    )
    print(f"\nLocal archive total: {p1_local + p2_local}/90  (Phase 1 stratat/cab/exclbb: {p1_local}/54, Phase 2 lru/belady: {p2_local}/36)")


if __name__ == "__main__":
    main()
