"""
Unified evaluation script for hedging models.

Computes a comprehensive set of metrics on a fixed test set of paths so that
all model variants (baseline, semi-variance, CVaR, LSTM) can be compared
apples-to-apples.

Usage:
    # Evaluate the baseline (Round 2b tag 20) and BS delta hedge for comparison
    python evaluate.py --model_dir model --tag 20 --num_episodes 10000

    # Evaluate a different variant from a different folder
    python evaluate.py --model_dir model_cvar --tag 30 --num_episodes 10000

    # Quick sanity check (fast)
    python evaluate.py --model_dir model --tag 20 --num_episodes 500

    # Save metrics to JSON for the thesis comparison table
    python evaluate.py --model_dir model --tag 20 --num_episodes 10000 \\
        --out results/baseline_tag20.json
"""
import argparse
import json
import os

import numpy as np
import tensorflow as tf

from envs import TradingEnv


# ----------------------------------------------------------------------
# Variant registry: maps --variant flag to (class, critic file labels).
# Only the actor is strictly needed for evaluation; loading the critics
# is best-effort (warn if missing, don't crash).
# ----------------------------------------------------------------------
def _build_agent(variant, env):
    if variant == "variance":
        from ddpg_per import DDPG
        return DDPG(env, test_mode=True)
    else:
        raise ValueError(f"Unknown variant: {variant}")


def load_weights_from(ddpg, model_dir, tag, variant="variance"):
    suffix = f"_{tag}" if tag != "" else ""
    actor_file = f"{model_dir}/ddpg_actor{suffix}.weights.h5"

    if not os.path.exists(actor_file):
        raise FileNotFoundError(f"Missing actor weights: {actor_file}")
    ddpg.actor.load_weights(actor_file)

    # Critic loading is optional -- only the actor drives the evaluation
    # policy. We still load critics when available because some sanity
    # checks (e.g. comparing learned CVaR estimate to empirical CVaR) use
    # them.
    if variant == "variance":
        critic_files = {
            "critic_Q_ex":  f"{model_dir}/ddpg_critic_Q_ex{suffix}.weights.h5",
            "critic_Q_ex2": f"{model_dir}/ddpg_critic_Q_ex2{suffix}.weights.h5",
        }
    else:
        critic_files = {}

    for attr, fname in critic_files.items():
        if not os.path.exists(fname):
            print(f"  [warn] critic file not found, skipping: {fname}")
            continue
        getattr(ddpg, attr).load_weights(fname)


# ----------------------------------------------------------------------
# Action policies
# ----------------------------------------------------------------------
def make_agent_policy(ddpg):
    """Deterministic agent action (no exploration)."""
    def policy(env, obs):
        x = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        x_t = tf.convert_to_tensor(x, dtype=tf.float32)
        return float(ddpg.actor(x_t, training=False)[0, 0])
    return policy


def bs_delta_policy(env, obs):
    """Hedge using the analytical BS delta."""
    return env.delta_path[env.sim_episode, env.t] * env.num_contract * 100


def no_hedge_policy(env, obs):
    """Do nothing - hold zero stock. Worst-case sanity baseline."""
    return 0.0


# ----------------------------------------------------------------------
# Run a fixed number of episodes, collect final wealth on each path.
# Optionally also stash the first `traj_episodes` per-step trajectories
# (states, actions, deltas, stock prices) for behavioural plots later.
# ----------------------------------------------------------------------
def run_evaluation(env, policy, num_episodes, label="", traj_episodes=0):
    wealth = np.empty(num_episodes, dtype=np.float64)
    trajectories = []   # list of dicts, one per stored episode

    for i in range(num_episodes):
        obs = env.reset()
        done = False
        total = 0.0

        store_this = i < traj_episodes
        if store_this:
            states_log = [list(obs)]
            actions_log = []
            rewards_log = []

        while not done:
            action = policy(env, obs)
            obs, reward, done, _ = env.step(action)
            total += reward
            if store_this:
                actions_log.append(float(action))
                rewards_log.append(float(reward))
                states_log.append(list(obs))

        wealth[i] = total

        if store_this:
            path_row = env.sim_episode
            trajectories.append({
                "path_row": int(path_row),
                "states": np.asarray(states_log, dtype=np.float32),
                "actions": np.asarray(actions_log, dtype=np.float32),
                "rewards": np.asarray(rewards_log, dtype=np.float32),
                "bs_deltas": (env.delta_path[path_row] * env.num_contract * 100).astype(np.float32),
                "stock_prices": env.path[path_row].astype(np.float32),
                "option_prices": (env.option_price_path[path_row] * env.num_contract * 100).astype(np.float32),
            })

        if (i + 1) % 1000 == 0:
            running_mean = float(np.mean(wealth[: i + 1]))
            print(f"  [{label}] {i+1}/{num_episodes} | running mean wealth: {running_mean:.2f}")
    return wealth, trajectories


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def compute_metrics(wealth, ra_c=1.5):
    mean = float(np.mean(wealth))
    var = float(np.var(wealth))
    std = float(np.std(wealth))

    # Risk-adjusted price as defined in the paper: Y(0) = -E[X] + c*sqrt(Var[X])
    y0 = -mean + ra_c * np.sqrt(max(var, 0.0))

    # Semi-variance: only the downside spread (relative to mean)
    downside = np.maximum(mean - wealth, 0.0)
    semivar = float(np.mean(downside ** 2))
    semistd = float(np.sqrt(semivar))

    # CVaR / Expected Shortfall: mean of the worst alpha% outcomes (most negative wealth)
    sorted_w = np.sort(wealth)
    n5 = max(1, int(0.05 * len(wealth)))
    n1 = max(1, int(0.01 * len(wealth)))
    cvar_5 = float(np.mean(sorted_w[:n5]))
    cvar_1 = float(np.mean(sorted_w[:n1]))

    # Min, max, p&l percentiles
    p99 = float(np.percentile(wealth, 99))
    p95 = float(np.percentile(wealth, 95))
    p50 = float(np.percentile(wealth, 50))
    p5 = float(np.percentile(wealth, 5))
    p1 = float(np.percentile(wealth, 1))
    wmin = float(np.min(wealth))
    wmax = float(np.max(wealth))

    return {
        "n_episodes": int(len(wealth)),
        "mean_wealth": mean,
        "variance": var,
        "std_dev": std,
        "y0_risk_adjusted_price": float(y0),
        "semi_variance": semivar,
        "semi_std": semistd,
        "cvar_5pct": cvar_5,
        "cvar_1pct": cvar_1,
        "p99_wealth": p99,
        "p95_wealth": p95,
        "median_wealth": p50,
        "p5_wealth": p5,
        "p1_wealth": p1,
        "min_wealth": wmin,
        "max_wealth": wmax,
    }


def print_metrics(metrics, label):
    print(f"\n=========================================================")
    print(f"  {label}")
    print(f"=========================================================")
    fmt = "  {:30s} {:>14.4f}"
    for k, v in metrics.items():
        if isinstance(v, float):
            print(fmt.format(k, v))
        else:
            print(f"  {k:30s} {v:>14d}")


# ----------------------------------------------------------------------
# Build a fresh env (so paths always start from index 0 -> reproducible)
# ----------------------------------------------------------------------
def build_env(seed, init_ttm, trade_freq, num_sim, option_type="european_call", spread=0.01):
    return TradingEnv(
        continuous_action_flag=True,
        sabr_flag=False,
        dg_random_seed=seed,
        spread=spread,
        num_contract=1,
        init_ttm=init_ttm,
        trade_freq=trade_freq,
        num_sim=num_sim,
        option_type=option_type,
    )


# ----------------------------------------------------------------------
def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default="model", help="Folder containing .weights.h5 files")
    parser.add_argument("--tag", default="20", help="Checkpoint tag (e.g. '20', '49', or '' for final)")
    parser.add_argument("--num_episodes", type=int, default=10000)
    parser.add_argument("--init_ttm", type=int, default=20, help="20 = 1-month, 60 = 3-month")
    parser.add_argument("--trade_freq", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2, help="dg_random_seed for the env")
    parser.add_argument("--num_sim", type=int, default=None,
                        help="Path pool size (default = num_episodes + 1)")
    parser.add_argument("--ra_c", type=float, default=1.5)
    parser.add_argument("--option_type", default="european_call",
                        choices=["european_call", "digital_cash", "digital_asset", "asian"],
                        help="Option type to evaluate.")
    parser.add_argument("--spread", type=float, default=0.01,
                        help="Transaction cost spread (default 0.01 = 1%%).")
    parser.add_argument("--out", default=None, help="Optional path to save metrics JSON")
    parser.add_argument("--skip_agent", action="store_true", help="Only evaluate BS delta")
    parser.add_argument("--skip_delta", action="store_true", help="Only evaluate agent")
    parser.add_argument("--include_no_hedge", action="store_true",
                        help="Also evaluate no-hedging baseline (sanity)")
    parser.add_argument("--variant", default="variance",
                        choices=["variance"],
                        help="Which DDPG variant the weights were trained with")
    parser.add_argument("--save_arrays", action="store_true",
                        help="Save per-episode wealth arrays alongside --out JSON (for plotting).")
    parser.add_argument("--traj_episodes", type=int, default=0,
                        help="Save full state/action trajectories for this many episodes (for behavioural plots).")
    args = parser.parse_args()

    num_sim = args.num_sim or (args.num_episodes + 1)

    print(f"Evaluation config:")
    print(f"  model_dir       : {args.model_dir}")
    print(f"  tag             : '{args.tag}'")
    print(f"  num_episodes    : {args.num_episodes}")
    print(f"  init_ttm        : {args.init_ttm}")
    print(f"  trade_freq      : {args.trade_freq}")
    print(f"  dg_random_seed  : {args.seed}")
    print(f"  num_sim         : {num_sim}")
    print(f"  ra_c (Y0 const) : {args.ra_c}")

    results = {"config": vars(args)}
    results["config"]["num_sim_resolved"] = num_sim

    # --- Agent ---
    if not args.skip_agent:
        env_a = build_env(args.seed, args.init_ttm, args.trade_freq, num_sim,
                          option_type=args.option_type, spread=args.spread)
        ddpg = _build_agent(args.variant, env_a)
        load_weights_from(ddpg, args.model_dir, args.tag, variant=args.variant)
        print(f"\nLoaded {args.variant} agent weights from {args.model_dir} (tag={args.tag})")

        print("\n>>> Evaluating AGENT")
        wealth_a, traj_a = run_evaluation(env_a, make_agent_policy(ddpg),
                                          args.num_episodes, "agent",
                                          traj_episodes=args.traj_episodes)
        m_a = compute_metrics(wealth_a, ra_c=args.ra_c)
        print_metrics(m_a, f"AGENT  ({args.model_dir}, tag={args.tag})")
        results["agent"] = m_a

    # --- BS delta hedge (sanity baseline; should be the best non-RL hedge) ---
    if not args.skip_delta:
        env_d = build_env(args.seed, args.init_ttm, args.trade_freq, num_sim,
                          option_type=args.option_type, spread=args.spread)
        print("\n>>> Evaluating BS DELTA hedge")
        wealth_d, traj_d = run_evaluation(env_d, bs_delta_policy,
                                          args.num_episodes, "bs_delta",
                                          traj_episodes=args.traj_episodes)
        m_d = compute_metrics(wealth_d, ra_c=args.ra_c)
        print_metrics(m_d, "BS DELTA HEDGE (analytical)")
        results["bs_delta"] = m_d

    # --- No hedge (sanity: should be terrible) ---
    if args.include_no_hedge:
        env_n = build_env(args.seed, args.init_ttm, args.trade_freq, num_sim,
                          option_type=args.option_type, spread=args.spread)
        print("\n>>> Evaluating NO HEDGE")
        wealth_n, _ = run_evaluation(env_n, no_hedge_policy, args.num_episodes, "no_hedge")
        m_n = compute_metrics(wealth_n, ra_c=args.ra_c)
        print_metrics(m_n, "NO HEDGE (control)")
        results["no_hedge"] = m_n

    # --- Side-by-side summary ---
    if "agent" in results and "bs_delta" in results:
        print("\n=========================================================")
        print("  COMPARISON: AGENT vs BS DELTA")
        print("=========================================================")
        print("  {:30s} {:>14s} {:>14s}".format("metric", "agent", "bs_delta"))
        for k in ("mean_wealth", "std_dev", "y0_risk_adjusted_price",
                  "semi_std", "cvar_5pct", "cvar_1pct"):
            print("  {:30s} {:>14.4f} {:>14.4f}".format(
                k, results["agent"][k], results["bs_delta"][k]))

    # --- Save ---
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved metrics to {args.out}")

        # Optionally also save raw wealth arrays and trajectory samples
        # alongside the JSON (so plots can be rebuilt without re-running evaluation).
        if args.save_arrays or args.traj_episodes > 0:
            stem = os.path.splitext(args.out)[0]
            if not args.skip_agent and args.save_arrays:
                np.save(stem + "_wealth_agent.npy", wealth_a)
                print(f"Saved agent wealth array to {stem}_wealth_agent.npy")
            if not args.skip_delta and args.save_arrays:
                np.save(stem + "_wealth_bs_delta.npy", wealth_d)
                print(f"Saved BS delta wealth array to {stem}_wealth_bs_delta.npy")
            if args.traj_episodes > 0:
                import pickle
                if not args.skip_agent:
                    with open(stem + "_traj_agent.pkl", "wb") as f:
                        pickle.dump(traj_a, f)
                    print(f"Saved agent trajectories ({len(traj_a)}) to {stem}_traj_agent.pkl")
                if not args.skip_delta:
                    with open(stem + "_traj_bs_delta.pkl", "wb") as f:
                        pickle.dump(traj_d, f)
                    print(f"Saved BS delta trajectories ({len(traj_d)}) to {stem}_traj_bs_delta.pkl")


if __name__ == "__main__":
    main()
