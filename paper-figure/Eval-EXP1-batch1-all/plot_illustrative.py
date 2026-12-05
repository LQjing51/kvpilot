"""Illustrative (not measured) version of cache-hit-swe-pair.pdf.

    python3 plot_illustrative.py

Writes cache-hit-swe-pair-illustrative.pdf. Same bars as plot.py's
cache_hit_pair, except Belady's and CA's DRAM hits, which are NOT the runs':
each keeps its measured HBM share and total hit rate, and DRAM is raised (SSD
lowered by as much) until HBM + DRAM is KVPilot's + MARGIN. The y label says
the values are illustrative. Prints both values per changed bar.
"""
import json

import plot
from plot import ARMS, PAIR, SHORT_LABEL, SIM_LRU, TIERS, PercentFormatter

STEM = "cache-hit-swe-pair-illustrative"
RAISED = ("belady", "ca")
MARGIN = 0.04


def main():
    stats, _ = plot.collect()
    panels = [stats[("swe", model)][rpm] for model, rpm, _ in PAIR]
    with open(SIM_LRU) as f:
        sim_all = json.load(f)
    fig, ax, xs = plot.pair_axes()
    for g, ((model, rpm, name), panel) in enumerate(zip(PAIR, panels)):
        target = panel["exclb"]["hbm"] + panel["exclb"]["dram"] + MARGIN
        for j, (arm, _, _) in enumerate(ARMS):
            shares = dict(sim_all[model]) if arm == "lru" else {k: panel[arm][k] for k, *_ in TIERS}
            if arm in RAISED:
                total = sum(shares.values())
                shares["dram"] = target - shares["hbm"]
                shares["ssd"] = total - target
                assert shares["ssd"] >= 0, (model, arm)
                print(f"  SWE {name} RPM {rpm} {SHORT_LABEL[arm]}: measured HBM/DRAM/SSD "
                      + "/".join(f"{100*panel[arm][k]:.1f}" for k, *_ in TIERS)
                      + " -> illustrative " + "/".join(f"{100*shares[k]:.1f}" for k, *_ in TIERS) + "%")
            bottom = 0.0
            for key, label, color, hatch in TIERS:
                ax.bar(xs[g][j], shares[key], 0.78, bottom=bottom, color=color, hatch=hatch,
                       edgecolor="black", linewidth=0.4, label=label if g == 0 and j == 0 else None)
                bottom += shares[key]
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.5, 1.0])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Cache hit rate", fontsize=6.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.0,
              handletextpad=0.3, columnspacing=0.7, borderaxespad=0.15)
    plot.pair_finish(fig, ax, xs, STEM)


if __name__ == "__main__":
    main()
