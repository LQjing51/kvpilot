#!/bin/bash
# One machine's queue of RPM panels, one service at a time; each argument is a
# panel, "<swe|tracelab> <q30|q36f8|q38> <rpm,rpm,...> [arm,arm,...]"
# (run_rpm.sh). Starts after a run_rpm.sh already running on the machine (a
# queue being replaced).
#   setsid nohup bash run_rpm_all.sh "swe q30 60,180,300" "tracelab q30 40,70,100" >> /root/exp1new-rpm.log 2>&1 < /dev/null &
# Split on 2026-11-26: Taiji-GPU SWE Qwen3.6 / Qwen3.8 / Qwen3-30B and TraceLab
# Qwen3-30B; Taiji-GPU-2 TraceLab Qwen3.6 and Qwen3.8.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
while pgrep -f "[r]un_rpm.sh" > /dev/null; do sleep 30; done
for panel in "$@"; do
    bash $HERE/run_rpm.sh $panel
done
echo "===== rpm all done $(date -u +%H:%M:%S)"
