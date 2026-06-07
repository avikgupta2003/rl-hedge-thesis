"""
Lightweight checkpoint sweep: for each actor tag in a model_dir, re-score the
SAME held-out path set and report Y(0) and mean|holding|, so we can pick the
best checkpoint and confirm the agent is genuinely hedging (non-zero holdings).

Builds the env (and thus the simulated paths) ONCE, then for each tag just
reloads the actor weights and replays the deterministic policy over the same
paths -- much faster than rebuilding the env per tag.

Usage:
    python sweep_checkpoints.py --model_dir model_asian_pnl --option_type asian
    python sweep_checkpoints.py --model_dir model_digital_cash --option_type digital_cash \
        --tags 5,10,15,20,25,30,35,40,45,49 --num_episodes 2000
"""
import argparse
import os

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import tensorflow as tf  # noqa: E402

from envs import TradingEnv  # noqa: E402
from evaluate import (  # noqa: E402
    _build_agent, load_weights_from, make_agent_policy,
    bs_delta_policy, compute_metrics,
)


def replay(env, policy, num_episodes):
    """Replay a deterministic policy from path 0; return wealth + mean|action|."""
    env.sim_episode = -1  # restart the path cursor so every tag sees the same paths
    wealth = np.empty(num_episodes, dtype=np.float64)
    abs_holdings = []
    for i in range(num_episodes):
        obs = env.reset()
        done = False
        total = 0.0
        while not done:
            action = policy(env, obs)
            abs_holdings.append(abs(float(action)))
            obs, reward, done, _ = env.step(action)
            total += reward
        wealth[i] = total
    return wealth, float(np.mean(abs_holdings))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", required=True)
    p.add_argument("--option_type", default="european_call",
                   choices=["european_call", "digital_cash", "digital_asset", "asian"])
    p.add_argument("--tags", default="5,10,15,20,25,30,35,40,45,49",
                   help="Comma-separated checkpoint tags to sweep.")
    p.add_argument("--num_episodes", type=int, default=2000)
    p.add_argument("--init_ttm", type=int, default=20)
    p.add_argument("--trade_freq", type=int, default=1)
    p.add_argument("--seed", type=int, default=2, help="Held-out path seed.")
    p.add_argument("--spread", type=float, default=0.01)
    p.add_argument("--ra_c", type=float, default=1.5)
    p.add_argument("--variant", default="variance", choices=["variance"])
    args = p.parse_args()

    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    num_sim = args.num_episodes + 1

    env = TradingEnv(
        continuous_action_flag=True, sabr_flag=False, dg_random_seed=args.seed,
        spread=args.spread, num_contract=1, init_ttm=args.init_ttm,
        trade_freq=args.trade_freq, num_sim=num_sim, option_type=args.option_type,
    )
    ddpg = _build_agent(args.variant, env)

    print(f"\nSweeping {args.model_dir}  ({args.option_type}, spread={args.spread}, "
          f"ra_c={args.ra_c}, seed={args.seed}, {args.num_episodes} paths)\n")

    # Delta benchmark (Y0 to beat)
    w_d, hold_d = replay(env, bs_delta_policy, args.num_episodes)
    m_d = compute_metrics(w_d, ra_c=args.ra_c)
    print(f"  BS DELTA   : Y0={m_d['y0_risk_adjusted_price']:9.2f}  "
          f"mean|hold|={hold_d:7.2f}  meanW={m_d['mean_wealth']:9.2f}  "
          f"std={m_d['std_dev']:8.2f}")
    print("  " + "-" * 70)

    best = None
    for tag in tags:
        actor_file = f"{args.model_dir}/ddpg_actor_{tag}.weights.h5"
        if not os.path.exists(actor_file):
            print(f"  tag {tag:>3}    : (missing {actor_file})")
            continue
        load_weights_from(ddpg, args.model_dir, tag, variant=args.variant)
        w_a, hold_a = replay(env, make_agent_policy(ddpg), args.num_episodes)
        m_a = compute_metrics(w_a, ra_c=args.ra_c)
        y0 = m_a["y0_risk_adjusted_price"]
        flag = ""
        if best is None or y0 < best[1]:
            best = (tag, y0)
            flag = "  <-- best so far"
        print(f"  tag {tag:>3}    : Y0={y0:9.2f}  mean|hold|={hold_a:7.2f}  "
              f"meanW={m_a['mean_wealth']:9.2f}  std={m_a['std_dev']:8.2f}{flag}")

    print("  " + "-" * 70)
    if best:
        verdict = "BEATS" if best[1] < m_d["y0_risk_adjusted_price"] else "loses to"
        print(f"  BEST: tag {best[0]} with Y0={best[1]:.2f}  ({verdict} delta "
              f"Y0={m_d['y0_risk_adjusted_price']:.2f})")


if __name__ == "__main__":
    main()
