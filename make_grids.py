"""
Assemble c-sweep figures: a Y(0)-vs-c curve and 2x2 contact-sheet grids that
tile the per-c panels (c = 0, 0.5, 1.5, 3) for each plot type. The individual
per-c PNGs remain available for proper LaTeX \subfloat assembly; these grids
are for quick visual review of the risk-aversion progression.

Usage:
    python make_grids.py --option european_call --label "European Call" \
        --jsons results/eu_c0.json,results/eu_c05.json,results/eu_c15.json,results/eu_c3.json \
        --cvals 0,0.5,1.5,3 --panel_dir figures/06_csweep/european \
        --labels c0,c05,c15,c3 --out_dir figures/06_csweep/european
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--option", required=True, help="file slug, e.g. european_call")
    p.add_argument("--label", required=True, help="display label, e.g. 'European Call'")
    p.add_argument("--jsons", required=True, help="comma-separated eval JSONs in c order")
    p.add_argument("--cvals", required=True, help="comma-separated c values")
    p.add_argument("--panel_dir", required=True, help="dir containing per-c subfolders")
    p.add_argument("--labels", required=True, help="comma-separated subfolder labels (c order)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--types", default="pnl_hist,hedge_grid,policy_heatmap")
    args = p.parse_args()

    jsons = args.jsons.split(",")
    cvals = [float(x) for x in args.cvals.split(",")]
    labels = args.labels.split(",")
    types = args.types.split(",")
    os.makedirs(args.out_dir, exist_ok=True)

    # --- Y(0) vs c curve (agents trained per c) ---
    agent_y0, delta_y0 = [], []
    for f in jsons:
        d = json.load(open(f))
        agent_y0.append(d["agent"]["y0_risk_adjusted_price"])
        delta_y0.append(d["bs_delta"]["y0_risk_adjusted_price"])
    plt.figure(figsize=(7, 5))
    plt.plot(cvals, delta_y0, "s--", color="#c0504d", label="Delta hedge")
    plt.plot(cvals, agent_y0, "o-", color="#2e6f8e", label="RL agent")
    plt.xlabel("risk-aversion coefficient  c")
    plt.ylabel("Y(0) risk-adjusted price (per contract)")
    plt.title(f"{args.label}: Y(0) vs risk aversion (agent retrained at each c)")
    plt.legend()
    plt.grid(alpha=0.3)
    out_curve = os.path.join(args.out_dir, f"{args.option}_Y0_vs_c.png")
    plt.savefig(out_curve, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"saved {out_curve}")
    print("  Y0 by c:")
    for c, a, dd in zip(cvals, agent_y0, delta_y0):
        flag = "agent beats" if a < dd else "delta beats"
        print(f"    c={c:<4}  agent={a:9.1f}  delta={dd:9.1f}  ({flag})")

    # --- 2x2 contact-sheet tiles per plot type ---
    for t in types:
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        for ax, lab, c in zip(axes.flat, labels, cvals):
            png = os.path.join(args.panel_dir, lab, f"{args.option}_{t}.png")
            if os.path.exists(png):
                ax.imshow(mpimg.imread(png))
            else:
                ax.text(0.5, 0.5, f"missing:\n{png}", ha="center", va="center", fontsize=8)
            ax.set_title(f"c = {c}", fontsize=14)
            ax.axis("off")
        fig.suptitle(f"{args.label}: {t} across risk aversion c", fontsize=16)
        out_tile = os.path.join(args.out_dir, f"{args.option}_grid_{t}.png")
        plt.savefig(out_tile, dpi=110, bbox_inches="tight")
        plt.close()
        print(f"saved {out_tile}")


if __name__ == "__main__":
    main()
