"""
Plotting script for the deep-hedging thesis.

Produces, for ONE option type, the two Qin-style figures plus a one-row
price table, all from data already saved by evaluate.py:

  <stem>_wealth_agent.npy      (terminal P&L per path, agent)
  <stem>_wealth_bs_delta.npy   (terminal P&L per path, delta hedge)
  <stem>_traj_agent.pkl        (per-step state/action trajectories, agent)
  <stem>.json                  (summary metrics incl. y0_risk_adjusted_price)

Outputs (into --out_dir):
  <name>_pnl_hist.png        Plot 1: terminal P&L distribution, agent vs delta
  <name>_hedge_ratio.png     Plot 2: hedge ratio vs stock price at a fixed time
  <name>_sample_path.png     Plot 3 (optional): one episode, holdings over time
  <name>_learning_curve.png  Plot 4 (optional): terminal wealth vs training episode
  <name>_policy_heatmap.png  Plot 5 (optional): learned hedge ratio over (S, ttm)
  price_table.csv            One row appended per option (analytic / RL / delta)

Units: everything is converted to PER-SHARE option-price units (divide the
100-share contract numbers by CONTRACT_SHARES) so the table matches Qin's
convention (an actual option price, not a percentage).

Usage:
  python plot_results.py \
      --stem results/baseline_tag20_with_arrays \
      --option_name "European Call" \
      --out_dir figures

For options without a closed-form price (e.g. Asian) pass --analytic_price
explicitly; otherwise the Black-Scholes call price is used by default.
"""
import argparse
import json
import os
import pickle

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

# A contract is 100 shares in this env (num_contract * 100). All saved
# numbers are for the whole contract; divide by this to get per-share price.
CONTRACT_SHARES = 100

# Simulation constants (from utils.get_sim_path) -- needed for analytic prices.
S0 = 100.0
K = 100.0
VOL = 0.2
R = 0.0
Q = 0.0
ANNUAL_DAYS = 250.0


def bs_call_price(S, K, T, r, q, vol):
    d1 = (np.log(S / K) + (r - q + vol * vol / 2) * T) / (vol * np.sqrt(T))
    d2 = d1 - vol * np.sqrt(T)
    return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def default_analytic_price(init_ttm_days):
    """Per-share analytic price. Defaults to the BS European call."""
    T = init_ttm_days / ANNUAL_DAYS
    return float(bs_call_price(S0, K, T, R, Q, VOL))


# ----------------------------------------------------------------------
# Plot 1: terminal P&L distribution, agent vs delta hedge
# ----------------------------------------------------------------------
def plot_pnl_hist(wealth_agent, wealth_delta, option_name, out_path):
    # Convert 100-share contract P&L -> per-share P&L for consistent units.
    wa = wealth_agent / CONTRACT_SHARES
    wd = wealth_delta / CONTRACT_SHARES

    lo = min(wa.min(), wd.min())
    hi = max(wa.max(), wd.max())
    bins = np.linspace(lo, hi, 80)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(wd, bins=bins, alpha=0.55, label="Delta hedge", color="#d1495b")
    ax.hist(wa, bins=bins, alpha=0.55, label="RL agent", color="#1f6f8b")

    for w, c, ls in [(wd, "#d1495b", "--"), (wa, "#1f6f8b", "--")]:
        ax.axvline(w.mean(), color=c, linestyle=ls, linewidth=1.2)

    ax.set_xlabel("Terminal hedging P&L (per share)")
    ax.set_ylabel("Frequency")
    ax.set_title(f"{option_name}: terminal P&L distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}")


# ----------------------------------------------------------------------
# Plot 2: hedge ratio vs stock price at a fixed time step
# ----------------------------------------------------------------------
def plot_hedge_ratio(traj_agent, option_name, out_path, t_frac=0.5):
    # Pick a fixed time index roughly mid-way through the option's life.
    n_steps = len(traj_agent[0]["actions"])
    t = int(round(t_frac * (n_steps - 1)))

    stock, agent_hold, delta_hold = [], [], []
    for ep in traj_agent:
        stock.append(float(ep["stock_prices"][t]))
        agent_hold.append(float(ep["actions"][t]) / CONTRACT_SHARES)
        delta_hold.append(float(ep["bs_deltas"][t]) / CONTRACT_SHARES)

    stock = np.array(stock)
    agent_hold = np.array(agent_hold)
    delta_hold = np.array(delta_hold)
    order = np.argsort(stock)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(stock, agent_hold, s=14, alpha=0.45,
               color="#1f6f8b", label="RL agent (per path)")

    # Binned mean of the agent scatter: a smooth "average policy" line that
    # is directly comparable to the analytic delta curve. The raw dots fan
    # out because the agent's action also depends on its current inventory
    # (a state variable that differs across paths at the same price/time);
    # averaging within price bins collapses that to the mean response.
    n_bins = min(25, max(8, len(stock) // 15))
    bin_edges = np.linspace(stock.min(), stock.max(), n_bins + 1)
    bin_idx = np.digitize(stock, bin_edges) - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)
    bin_mid, bin_mean = [], []
    for b in range(n_bins):
        sel = bin_idx == b
        if sel.sum() >= 3:
            bin_mid.append(0.5 * (bin_edges[b] + bin_edges[b + 1]))
            bin_mean.append(agent_hold[sel].mean())
    if bin_mid:
        ax.plot(bin_mid, bin_mean, color="#1f6f8b", linewidth=2.2,
                label="RL agent (binned mean)")

    ax.plot(stock[order], delta_hold[order], color="#d1495b",
            linewidth=2.0, label="Analytic delta")
    ax.axvline(K, color="grey", linestyle=":", linewidth=1.0, label="Strike")

    ttm_days = n_steps - t
    ax.set_xlabel("Stock price")
    ax.set_ylabel("Hedge ratio (shares held, per unit option)")
    ax.set_title(f"{option_name}: hedge ratio vs stock price "
                 f"(t = step {t}, ~{ttm_days} days to maturity)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}")


# ----------------------------------------------------------------------
# Plot 3: sample path — stock price + holdings over one episode
# ----------------------------------------------------------------------
def plot_sample_path(traj_agent, traj_delta, option_name, out_path, ep_idx=0):
    ep_a = traj_agent[ep_idx]
    ep_d = traj_delta[ep_idx]

    stock = np.array(ep_a["stock_prices"])
    agent_hold = np.array(ep_a["actions"]) / CONTRACT_SHARES
    delta_hold = np.array(ep_d["actions"]) / CONTRACT_SHARES
    steps = np.arange(len(stock))
    action_steps = np.arange(len(agent_hold))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=False)

    ax1.plot(steps, stock, color="#333333", linewidth=1.5, label="Stock price")
    # Asian: overlay the running average that actually drives the payoff.
    states_a = np.asarray(ep_a["states"], dtype=float)
    if states_a.shape[1] >= 4:
        ax1.plot(np.arange(len(states_a)), states_a[:, 3], color="#1f6f8b",
                 linewidth=1.4, linestyle="--", label="Running average")
    ax1.axhline(K, color="grey", linestyle=":", linewidth=1.0, label="Strike")
    ax1.set_ylabel("Stock price")
    ax1.set_title(f"{option_name}: sample path (episode {ep_idx})")
    ax1.legend(fontsize=9)

    ax2.step(action_steps, agent_hold, where="post",
             color="#1f6f8b", linewidth=1.4, label="RL agent")
    ax2.step(action_steps, delta_hold, where="post",
             color="#d1495b", linewidth=1.4, linestyle="--", label="Analytic delta")
    ax2.set_xlabel("Time step")
    ax2.set_ylabel("Shares held (per unit option)")
    ax2.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}")


# ----------------------------------------------------------------------
# Realised per-share payoff of one stored trajectory (per option type)
# ----------------------------------------------------------------------
def _realised_payoff(ep, option_type):
    """Per-share terminal payoff actually realised on this path."""
    S = np.asarray(ep["stock_prices"], dtype=float)
    ST = float(S[-1])
    states = np.asarray(ep["states"], dtype=float)
    if option_type == "asian":
        # Average that drives the payoff = final running average (4th state),
        # falling back to the mean of the stored prices if unavailable.
        avg = float(states[-1, 3]) if states.shape[1] >= 4 else float(S.mean())
        return max(avg - K, 0.0)
    if option_type == "digital_cash":
        return 1.0 if ST > K else 0.0
    if option_type == "digital_asset":
        return ST if ST > K else 0.0
    return max(ST - K, 0.0)  # european_call


# ----------------------------------------------------------------------
# Plot A1: terminal wealth vs realised payoff (hedging effectiveness)
# ----------------------------------------------------------------------
def plot_wealth_vs_payoff(traj_agent, option_name, option_type, out_path):
    """Scatter terminal hedging wealth against the realised option payoff.

    This is the right "did it hedge?" plot for a path-dependent option, where
    a hedge-ratio-vs-spot curve is ill-posed. A position fully exposed to the
    payoff (no hedge) lies on a slope -1 line; a perfect hedge makes wealth
    independent of the payoff (slope 0). The agent's fitted slope quantifies
    how much exposure it actually removed."""
    payoff = np.array([_realised_payoff(ep, option_type) for ep in traj_agent])
    wealth = np.array([float(np.sum(ep["rewards"])) for ep in traj_agent]) / CONTRACT_SHARES

    slope, intercept = np.polyfit(payoff, wealth, 1)
    xr = np.linspace(payoff.min(), payoff.max(), 50)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(payoff, wealth, s=14, alpha=0.4, color="#1f6f8b",
               label="RL agent (per path)")
    # Reference lines sharing the agent's intercept, bracketing the two ideals.
    ax.plot(xr, intercept - xr, color="#d1495b", linestyle="--", linewidth=1.6,
            label="No hedge (slope -1)")
    ax.axhline(intercept, color="grey", linestyle=":", linewidth=1.4,
               label="Perfect hedge (slope 0)")
    ax.plot(xr, intercept + slope * xr, color="#1f6f8b", linewidth=2.2,
            label=f"Agent fit (slope {slope:+.2f})")

    ax.set_xlabel("Realised option payoff (per share)")
    ax.set_ylabel("Terminal hedging wealth (per share)")
    ax.set_title(f"{option_name}: hedging effectiveness")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}  (agent slope {slope:+.3f}; 0=perfect, -1=unhedged)")


# ----------------------------------------------------------------------
# Plot A2: hedge ratio vs running-average moneyness (Asian)
# ----------------------------------------------------------------------
def plot_hedge_vs_average(traj_agent, option_name, out_path, t_frac=0.5):
    """For the Asian option, plot the agent's holding against the RUNNING
    AVERAGE (the payoff's sufficient statistic) at a fixed time, rather than
    against the spot. A flat cloud means the agent ignores the average."""
    states0 = np.asarray(traj_agent[0]["states"], dtype=float)
    if states0.shape[1] < 4:
        print("  [skip] hedge_vs_avg: trajectories have no running-average state")
        return

    n_steps = len(traj_agent[0]["actions"])
    t = int(round(t_frac * (n_steps - 1)))

    avg, hold = [], []
    for ep in traj_agent:
        avg.append(float(np.asarray(ep["states"], dtype=float)[t, 3]) / K)
        hold.append(float(ep["actions"][t]) / CONTRACT_SHARES)
    avg = np.array(avg)
    hold = np.array(hold)

    # Binned mean (the "average policy" line).
    n_bins = min(25, max(8, len(avg) // 15))
    edges = np.linspace(avg.min(), avg.max(), n_bins + 1)
    idx = np.clip(np.digitize(avg, edges) - 1, 0, n_bins - 1)
    bm_x, bm_y = [], []
    for b in range(n_bins):
        sel = idx == b
        if sel.sum() >= 3:
            bm_x.append(0.5 * (edges[b] + edges[b + 1]))
            bm_y.append(hold[sel].mean())

    ttm_days = n_steps - t
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(avg, hold, s=14, alpha=0.45, color="#1f6f8b",
               label="RL agent (per path)")
    if bm_x:
        ax.plot(bm_x, bm_y, color="#1f6f8b", linewidth=2.2, label="Binned mean")
    ax.axvline(1.0, color="grey", linestyle=":", linewidth=1.0,
               label="Average = strike")
    ax.set_xlabel("Running-average moneyness  $A_t / K$")
    ax.set_ylabel("Hedge ratio (shares held, per unit option)")
    ax.set_title(f"{option_name}: hedge ratio vs running average "
                 f"(t = step {t}, ~{ttm_days} days to maturity)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}")


# ----------------------------------------------------------------------
# Plot A3: policy heatmap over (spot, running average) at a fixed time (Asian)
# ----------------------------------------------------------------------
def plot_policy_heatmap_savg(actor, env, option_name, out_path,
                             t_frac=0.5, s_min=85.0, s_max=115.0, n=70):
    """Asian diagnostic: sweep BOTH the spot and the running average at a fixed
    time, position 0. If the heatmap is flat along the running-average axis,
    the agent is ignoring the path-dependence (the likely failure mode)."""
    if env.num_state < 4:
        print("  [skip] savg_heatmap: env has no running-average state")
        return
    import tensorflow as tf

    n_steps = env.num_period - 1
    t = int(round(t_frac * (n_steps - 1)))
    ttm_days = float(env.ttm_array[t])

    s_grid = np.linspace(s_min, s_max, n)
    a_grid = np.linspace(s_min, s_max, n)
    Z = np.zeros((n, n))  # rows: running avg, cols: spot
    for i, a in enumerate(a_grid):
        states = np.column_stack([
            s_grid, np.zeros(n), np.full(n, ttm_days), np.full(n, a)])
        x = tf.convert_to_tensor(states.astype(np.float32))
        Z[i] = actor(x, training=False).numpy().flatten() / CONTRACT_SHARES

    vmax = float(np.nanmax(Z))
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    mesh = ax.pcolormesh(s_grid, a_grid, Z, shading="auto", cmap="viridis",
                         vmin=0.0, vmax=vmax)
    ax.axvline(K, color="white", linestyle=":", linewidth=1.0)
    ax.axhline(K, color="white", linestyle=":", linewidth=1.0)
    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label("Hedge ratio (shares held, per unit option)")
    ax.set_xlabel("Stock price  $S_t$")
    ax.set_ylabel("Running average  $A_t$")
    ax.set_title(f"{option_name}: learned policy at ~{ttm_days:.0f} days "
                 f"(position fixed at 0)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}")


# ----------------------------------------------------------------------
# Plot 4: sensitivity — Y(0) vs a single parameter (ra_c or spread)
# ----------------------------------------------------------------------
def plot_sensitivity(json_paths, param_values, param_name, option_name, out_path):
    """
    json_paths   : list of paths to evaluate.py JSON outputs
    param_values : list of numeric values (same order as json_paths)
    param_name   : axis label, e.g. "ra_c" or "spread"
    """
    agent_prices, delta_prices = [], []
    for jp in json_paths:
        with open(jp) as f:
            m = json.load(f)
        agent_prices.append(m["agent"]["y0_risk_adjusted_price"] / CONTRACT_SHARES)
        delta_prices.append(m["bs_delta"]["y0_risk_adjusted_price"] / CONTRACT_SHARES)

    xs = np.array(param_values, dtype=float)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(xs, agent_prices, color="#1f6f8b", marker="o", linewidth=1.8, label="RL agent")
    ax.plot(xs, delta_prices, color="#d1495b", marker="s", linewidth=1.8,
            linestyle="--", label="Delta hedge")
    ax.set_xlabel(param_name)
    ax.set_ylabel("Risk-adjusted price Y(0) (per share)")
    ax.set_title(f"{option_name}: Y(0) vs {param_name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}")


# ----------------------------------------------------------------------
# Plot 5: learning curve — terminal wealth (per share) vs training episode
# ----------------------------------------------------------------------
def plot_learning_curve(history_csv, option_name, out_path,
                        analytic_price=None, smooth_window=5):
    """Read a training-history CSV (episode, episode_w_T, loss_ex, loss_ex2)
    and plot the per-share terminal wealth against the training episode.

    episode_w_T is the summed reward over ONE sampled path at each checkpoint,
    so it is noisy; we overlay a rolling mean. A perfectly hedged short option
    converges towards a terminal wealth of -(fair option price), which we draw
    as a reference line when an analytic price is supplied."""
    rows = np.genfromtxt(history_csv, delimiter=",", names=True)
    episodes = np.atleast_1d(rows["episode"])
    w_T = np.atleast_1d(rows["episode_w_T"]) / CONTRACT_SHARES  # -> per share

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(episodes, w_T, color="#1f6f8b", alpha=0.35, linewidth=1.0,
            label="Terminal wealth (sampled path)")

    if len(w_T) >= smooth_window:
        kernel = np.ones(smooth_window) / smooth_window
        smooth = np.convolve(w_T, kernel, mode="valid")
        smooth_x = episodes[smooth_window - 1:]
        ax.plot(smooth_x, smooth, color="#1f6f8b", linewidth=2.2,
                label=f"Rolling mean ({smooth_window})")

    if analytic_price is not None:
        ax.axhline(-analytic_price, color="#d1495b", linestyle="--",
                   linewidth=1.4, label="Ideal: -(fair price)")

    ax.set_xlabel("Training episode")
    ax.set_ylabel("Terminal hedging wealth (per share)")
    ax.set_title(f"{option_name}: training convergence")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}")


# ----------------------------------------------------------------------
# Plot 6: policy heatmap — learned hedge ratio over (stock price, ttm)
# ----------------------------------------------------------------------
def load_actor(model_dir, tag, option_type, init_ttm, trade_freq=1):
    """Build a test-mode DDPG (to size the network correctly) and load actor
    weights. Returns (keras actor model, env). Imports TF lazily so the other
    plots don't pay the import cost."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    from envs import TradingEnv
    from ddpg_per import DDPG

    # num_sim=2 keeps the throwaway simulation trivially cheap; we only need
    # the env to tell the network its input size (num_state) and scale.
    env = TradingEnv(
        continuous_action_flag=True, sabr_flag=False, dg_random_seed=1,
        init_ttm=init_ttm, trade_freq=trade_freq, spread=0.01,
        num_contract=1, num_sim=2, option_type=option_type,
    )
    agent = DDPG(env, test_mode=True)

    suffix = f"_{tag}" if str(tag) != "" else ""
    actor_file = f"{model_dir}/ddpg_actor{suffix}.weights.h5"
    if not os.path.exists(actor_file):
        raise FileNotFoundError(f"Missing actor weights: {actor_file}")
    agent.actor.load_weights(actor_file)
    return agent.actor, env


def plot_policy_heatmap(actor, env, option_name, out_path,
                        s_min=85.0, s_max=115.0, n_s=80):
    """Evaluate the trained actor on a grid of (stock price, time-to-maturity)
    with the current position fixed at 0, producing a full map of the learned
    hedge ratio. Fixing position=0 shows the agent's *target* holding ignoring
    inventory (the policy genuinely also depends on current holdings via the
    transaction-cost term, so this is the standard simplifying snapshot)."""
    import tensorflow as tf

    # Ascending positive days-to-maturity (drop the terminal ttm=0 row).
    ttm_grid = np.sort(env.ttm_array[env.ttm_array > 0])
    s_grid = np.linspace(s_min, s_max, n_s)

    Z = np.zeros((len(ttm_grid), n_s))
    for i, ttm in enumerate(ttm_grid):
        if env.num_state == 4:
            # Asian: 4th input is the running average; with no path context we
            # set it to the current spot (an at-the-money-ish assumption).
            states = np.column_stack([
                s_grid, np.zeros(n_s), np.full(n_s, ttm), s_grid])
        else:
            states = np.column_stack([s_grid, np.zeros(n_s), np.full(n_s, ttm)])
        x = tf.convert_to_tensor(states.astype(np.float32))
        Z[i] = actor(x, training=False).numpy().flatten() / CONTRACT_SHARES

    # Colour range adapts to the option: a vanilla / digital-cash hedge ratio
    # lives in [0, 1], but the digital-asset delta peaks around 30+ shares per
    # unit option, so a fixed [0, 1] scale would clip almost everything.
    vmax = float(np.nanmax(Z))
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    mesh = ax.pcolormesh(s_grid, ttm_grid, Z, shading="auto", cmap="viridis",
                         vmin=0.0, vmax=vmax)
    ax.axvline(K, color="white", linestyle=":", linewidth=1.2)
    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label("Hedge ratio (shares held, per unit option)")
    ax.set_xlabel("Stock price")
    ax.set_ylabel("Days to maturity")
    ax.set_title(f"{option_name}: learned policy (position fixed at 0)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}")


# ----------------------------------------------------------------------
# Plot 7: Qin Fig-6-style grid — smooth hedge ratio vs price at 4 times
# ----------------------------------------------------------------------
def _analytic_delta_curve(option_type, s_grid, ttm_days, n_remaining):
    """Per-share analytic delta on a price grid for the supported options.
    Mirrors the formulas used to build env.delta_path in utils.py."""
    from utils import (bs_call, digital_cash_call, digital_asset_call,
                       geometric_asian_call)
    T = ttm_days / ANNUAL_DAYS
    if option_type == "digital_cash":
        _, d = digital_cash_call(s_grid, K, T, R, VOL)
    elif option_type == "digital_asset":
        _, d = digital_asset_call(s_grid, K, T, R, VOL)
    elif option_type == "asian":
        _, d = geometric_asian_call(s_grid, K, T, R, VOL, n_remaining)
    else:  # european_call
        _, d = bs_call(VOL, T, s_grid, K, R, Q)
    return np.asarray(d, dtype=float)


def plot_hedge_ratio_grid(actor, env, option_name, out_path,
                          t_fracs=(0.2, 0.4, 0.6, 0.8),
                          s_min=85.0, s_max=115.0, n_s=120):
    """Qin Fig-6-style 2x2 grid: at four points through the option's life,
    sweep the trained actor over a dense price grid (position fixed at 0) and
    overlay the analytic delta. Smooth lines, directly comparable to the
    benchmark, showing the strategy tightening towards delta as t -> T."""
    import tensorflow as tf

    n_steps = env.num_period - 1
    s_grid = np.linspace(s_min, s_max, n_s)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), sharex=True, sharey=True)
    for ax, tf_ in zip(axes.flat, t_fracs):
        t = int(round(tf_ * (n_steps - 1)))
        ttm_days = float(env.ttm_array[t])
        n_remaining = n_steps - t

        if env.num_state == 4:
            states = np.column_stack([
                s_grid, np.zeros(n_s), np.full(n_s, ttm_days), s_grid])
        else:
            states = np.column_stack([s_grid, np.zeros(n_s), np.full(n_s, ttm_days)])
        x = tf.convert_to_tensor(states.astype(np.float32))
        agent_ratio = actor(x, training=False).numpy().flatten() / CONTRACT_SHARES

        delta = _analytic_delta_curve(env.option_type, s_grid, ttm_days, n_remaining)

        ax.plot(s_grid, agent_ratio, color="#1f6f8b", linewidth=2.0,
                label="RL agent")
        ax.plot(s_grid, delta, color="#d1495b", linewidth=2.0,
                linestyle="--", label="Analytic delta")
        ax.axvline(K, color="grey", linestyle=":", linewidth=1.0)
        ax.set_title(f"t/T = {tf_:.1f}  (~{ttm_days:.0f} days to maturity)",
                     fontsize=10)
        ax.grid(alpha=0.2)

    for ax in axes[-1, :]:
        ax.set_xlabel("Stock price")
    for ax in axes[:, 0]:
        ax.set_ylabel("Hedge ratio (per unit option)")
    axes[0, 0].legend(fontsize=9)
    fig.suptitle(f"{option_name}: hedge ratio vs stock price through time",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}")


# ----------------------------------------------------------------------
# Table row: analytic / RL / delta price, per share
# ----------------------------------------------------------------------
def append_price_table(metrics, option_name, analytic_price, csv_path):
    rl_price = metrics["agent"]["y0_risk_adjusted_price"] / CONTRACT_SHARES
    delta_price = metrics["bs_delta"]["y0_risk_adjusted_price"] / CONTRACT_SHARES

    header = "option,analytic_price,rl_price,delta_price\n"
    row = f"{option_name},{analytic_price:.4f},{rl_price:.4f},{delta_price:.4f}\n"

    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a") as f:
        if write_header:
            f.write(header)
        f.write(row)

    print("\n  Price table row (per share):")
    print(f"    {'option':22s} {'analytic':>10s} {'RL':>10s} {'delta':>10s}")
    print(f"    {option_name:22s} {analytic_price:>10.4f} "
          f"{rl_price:>10.4f} {delta_price:>10.4f}")
    print(f"  appended to {csv_path}")


# ----------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="standard",
                   choices=["standard", "sensitivity"],
                   help="'standard': per-option figures from one evaluation stem. "
                        "'sensitivity': Y(0) vs param sweep from multiple JSON files.")

    # --- standard mode args ---
    p.add_argument("--stem", default=None,
                   help="[standard] Path prefix of the saved evaluation files.")
    p.add_argument("--option_name", default=None,
                   help='[standard] Label, e.g. "European Call".')
    p.add_argument("--analytic_price", type=float, default=None,
                   help="[standard] Per-share analytic/MC price. Defaults to BS call.")
    p.add_argument("--t_frac", type=float, default=0.5,
                   help="[standard] Fraction through option life for hedge-ratio snapshot.")
    p.add_argument("--sample_path", action="store_true",
                   help="[standard] Also generate the sample path figure.")
    p.add_argument("--sample_ep", type=int, default=0,
                   help="[standard] Episode index to use for the sample path plot.")
    p.add_argument("--history_csv", default=None,
                   help="[standard] Training-history CSV; if given, draw the "
                        "learning-curve figure.")
    p.add_argument("--policy_heatmap", action="store_true",
                   help="[standard] Draw the learned-policy heatmap (requires "
                        "--model_dir, --tag, --option_type).")
    p.add_argument("--hedge_grid", action="store_true",
                   help="[standard] Draw the 2x2 hedge-ratio-vs-price grid at "
                        "four times (requires --model_dir, --tag, --option_type).")
    p.add_argument("--model_dir", default=None,
                   help="[standard] Folder with .weights.h5 files (for heatmap).")
    p.add_argument("--tag", default=None,
                   help="[standard] Actor checkpoint tag (for heatmap).")
    p.add_argument("--option_type", default="european_call",
                   choices=["european_call", "digital_cash", "digital_asset", "asian"],
                   help="[standard] Option type for the policy heatmap env.")
    p.add_argument("--heatmap_s_min", type=float, default=85.0,
                   help="[standard] Min stock price for the policy heatmap.")
    p.add_argument("--heatmap_s_max", type=float, default=115.0,
                   help="[standard] Max stock price for the policy heatmap.")
    p.add_argument("--wealth_vs_payoff", action="store_true",
                   help="[standard] Scatter terminal wealth vs realised payoff "
                        "(hedging-effectiveness plot; works for any option).")
    p.add_argument("--hedge_vs_avg", action="store_true",
                   help="[standard] Asian: hedge ratio vs running-average moneyness.")
    p.add_argument("--savg_heatmap", action="store_true",
                   help="[standard] Asian: policy heatmap over (spot, running average). "
                        "Requires --model_dir, --tag, --option_type asian.")

    # --- sensitivity mode args ---
    p.add_argument("--json_files", nargs="+", default=None,
                   help="[sensitivity] Space-separated list of evaluate.py JSON paths.")
    p.add_argument("--param_values", nargs="+", type=float, default=None,
                   help="[sensitivity] Numeric param values matching --json_files order.")
    p.add_argument("--param_name", default="ra_c",
                   help="[sensitivity] Axis label, e.g. 'ra_c' or 'spread'.")

    # --- shared args ---
    p.add_argument("--out_dir", default="figures")

    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- sensitivity mode ----
    if args.mode == "sensitivity":
        if not args.json_files or not args.param_values or not args.option_name:
            p.error("--mode sensitivity requires --json_files, --param_values, --option_name")
        safe = args.option_name.lower().replace(" ", "_")
        out = os.path.join(args.out_dir, f"{safe}_sensitivity_{args.param_name}.png")
        print(f"Plotting sensitivity ({args.param_name}) for {args.option_name}")
        plot_sensitivity(args.json_files, args.param_values,
                         args.param_name, args.option_name, out)
        return

    # ---- standard mode ----
    if not args.stem or not args.option_name:
        p.error("--mode standard requires --stem and --option_name")

    safe = args.option_name.lower().replace(" ", "_")

    wealth_agent = np.load(args.stem + "_wealth_agent.npy")
    wealth_delta = np.load(args.stem + "_wealth_bs_delta.npy")
    with open(args.stem + "_traj_agent.pkl", "rb") as f:
        traj_agent = pickle.load(f)
    with open(args.stem + ".json") as f:
        metrics = json.load(f)

    init_ttm = metrics["config"].get("init_ttm", 20)
    analytic = (args.analytic_price if args.analytic_price is not None
                else default_analytic_price(init_ttm))

    print(f"Plotting {args.option_name}")
    plot_pnl_hist(wealth_agent, wealth_delta, args.option_name,
                  os.path.join(args.out_dir, f"{safe}_pnl_hist.png"))
    plot_hedge_ratio(traj_agent, args.option_name,
                     os.path.join(args.out_dir, f"{safe}_hedge_ratio.png"),
                     t_frac=args.t_frac)
    append_price_table(metrics, args.option_name, analytic,
                       os.path.join(args.out_dir, "price_table.csv"))

    if args.sample_path:
        traj_delta_path = args.stem + "_traj_bs_delta.pkl"
        with open(traj_delta_path, "rb") as f:
            traj_delta = pickle.load(f)
        plot_sample_path(traj_agent, traj_delta, args.option_name,
                         os.path.join(args.out_dir, f"{safe}_sample_path.png"),
                         ep_idx=args.sample_ep)

    if args.wealth_vs_payoff:
        plot_wealth_vs_payoff(traj_agent, args.option_name, args.option_type,
                              os.path.join(args.out_dir, f"{safe}_wealth_vs_payoff.png"))

    if args.hedge_vs_avg:
        plot_hedge_vs_average(traj_agent, args.option_name,
                              os.path.join(args.out_dir, f"{safe}_hedge_vs_avg.png"),
                              t_frac=args.t_frac)

    if args.history_csv:
        plot_learning_curve(args.history_csv, args.option_name,
                            os.path.join(args.out_dir, f"{safe}_learning_curve.png"),
                            analytic_price=analytic)

    if args.policy_heatmap or args.hedge_grid or args.savg_heatmap:
        if not args.model_dir or args.tag is None:
            p.error("--policy_heatmap / --hedge_grid / --savg_heatmap require "
                    "--model_dir and --tag")
        # Load the actor once; reuse for all actor-driven figures.
        actor, env = load_actor(args.model_dir, args.tag, args.option_type, init_ttm)
        if args.policy_heatmap:
            plot_policy_heatmap(actor, env, args.option_name,
                                os.path.join(args.out_dir, f"{safe}_policy_heatmap.png"),
                                s_min=args.heatmap_s_min, s_max=args.heatmap_s_max)
        if args.hedge_grid:
            plot_hedge_ratio_grid(actor, env, args.option_name,
                                  os.path.join(args.out_dir, f"{safe}_hedge_grid.png"),
                                  s_min=args.heatmap_s_min, s_max=args.heatmap_s_max)
        if args.savg_heatmap:
            plot_policy_heatmap_savg(actor, env, args.option_name,
                                     os.path.join(args.out_dir, f"{safe}_savg_heatmap.png"),
                                     t_frac=args.t_frac,
                                     s_min=args.heatmap_s_min, s_max=args.heatmap_s_max)


if __name__ == "__main__":
    main()
