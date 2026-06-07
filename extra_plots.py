"""
Two trajectory-based figures, computed from saved eval pickles (no retraining):

  hedge_over_time : agent vs delta hedge ratio along ONE path (Qin Fig-17 style).
                    For c-sweep grids, use the SAME --ep_idx across all c.
  turnover        : mean cumulative shares traded (agent vs delta) over time,
                    averaged across the saved paths -- visualises the
                    transaction-cost saving (the agent trades less).
  pick            : print the index of an illustrative path (crosses the strike
                    in the second half, ends near it) so the same path can be
                    reused across c.

Reads <stem>_traj_agent.pkl and <stem>_traj_bs_delta.pkl.
"""
import argparse
import pickle

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONTRACT_SHARES = 100
K = 100.0


def load(stem, which):
    with open(f"{stem}_traj_{which}.pkl", "rb") as f:
        return pickle.load(f)


def _cross_score(ep):
    S = np.asarray(ep["stock_prices"], dtype=float)
    half = len(S) // 2
    crossed = bool(np.any((S[half:-1] - K) * (S[half + 1:] - K) < 0))
    return (1 if crossed else 0, -abs(S[-1] - K))


def pick(stem):
    A = load(stem, "agent")
    order = sorted(((_cross_score(ep), i) for i, ep in enumerate(A)), reverse=True)
    return order[0][1]


def hedge_over_time(stem, name, ep_idx, out):
    A = load(stem, "agent")
    D = load(stem, "bs_delta")
    a = np.asarray(A[ep_idx]["actions"], dtype=float) / CONTRACT_SHARES
    d = np.asarray(D[ep_idx]["actions"], dtype=float) / CONTRACT_SHARES
    t = np.arange(len(a))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.step(t, a, where="post", color="#1f6f8b", linewidth=1.7, label="RL agent")
    ax.step(t, d, where="post", color="#d1495b", linewidth=1.7, linestyle="--",
            label="Analytic delta")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Shares held (per unit option)")
    ax.set_title(f"{name}: hedge ratio over time (path {ep_idx})")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved {out}")


def _mean_cum_turnover(traj):
    curves = []
    for ep in traj:
        h = np.asarray(ep["actions"], dtype=float) / CONTRACT_SHARES
        h = np.concatenate([[0.0], h])            # start flat, count the opening trade
        curves.append(np.cumsum(np.abs(np.diff(h))))
    L = min(len(c) for c in curves)
    return np.array([c[:L] for c in curves]).mean(axis=0)


def turnover(stem, name, out):
    ta = _mean_cum_turnover(load(stem, "agent"))
    td = _mean_cum_turnover(load(stem, "bs_delta"))
    t = np.arange(len(ta))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(t, td, color="#d1495b", linestyle="--", linewidth=1.9,
            label=f"Delta hedge (total {td[-1]:.2f})")
    ax.plot(t, ta, color="#1f6f8b", linewidth=1.9,
            label=f"RL agent (total {ta[-1]:.2f})")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Cumulative shares traded (per unit option)")
    ax.set_title(f"{name}: trading activity (mean over paths)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    ratio = ta[-1] / td[-1] if td[-1] else float("nan")
    print(f"saved {out}  agent_total={ta[-1]:.2f}  delta_total={td[-1]:.2f}  "
          f"agent/delta={ratio:.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["hedge_over_time", "turnover", "pick"])
    p.add_argument("--stem", required=True)
    p.add_argument("--option_name", default="")
    p.add_argument("--ep_idx", type=int, default=0)
    p.add_argument("--out", default="")
    a = p.parse_args()
    if a.mode == "pick":
        print(pick(a.stem))
    elif a.mode == "hedge_over_time":
        hedge_over_time(a.stem, a.option_name, a.ep_idx, a.out)
    elif a.mode == "turnover":
        turnover(a.stem, a.option_name, a.out)
