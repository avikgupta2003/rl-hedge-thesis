"""
Training launcher for the deep-hedging DDPG agent.

Replaces the hardcoded __main__ block in ddpg_per.py with a proper CLI so
that all four option types can be trained from one script.

Usage examples:
    # Train from scratch (digital cash)
    python train.py --option_type digital_cash --model_dir model_digital_cash

    # Resume from a checkpoint (tag = episode/1000)
    python train.py --option_type digital_asset --model_dir model_digital_asset --load_tag 20

    # Asian option (4-input actor — cannot warm-start from 3-input weights)
    python train.py --option_type asian --model_dir model_asian

    # Re-run the European call baseline
    python train.py --option_type european_call --model_dir model --load_tag 48

Fixed settings for the thesis (transaction cost 1%, daily, ra_c 1.5) are the
defaults; override via flags if needed.
"""
import argparse
import os

import tensorflow as tf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--option_type", default="european_call",
                        choices=["european_call", "digital_cash", "digital_asset", "asian"])
    parser.add_argument("--model_dir", default="model",
                        help="Directory to save/load weights (created if absent).")
    parser.add_argument("--load_tag", default="",
                        help="Checkpoint tag to warm-start from (empty = from scratch). "
                             "Asian cannot warm-start from a European call model.")
    parser.add_argument("--episodes", type=int, default=50001)
    parser.add_argument("--num_sim", type=int, default=50002,
                        help="Number of pre-simulated paths (should be > episodes).")
    parser.add_argument("--init_ttm", type=int, default=20,
                        help="Initial time-to-maturity in trading days.")
    parser.add_argument("--trade_freq", type=int, default=1)
    parser.add_argument("--spread", type=float, default=0.01,
                        help="One-way proportional transaction cost (1% = 0.01).")
    parser.add_argument("--ra_c", type=float, default=1.5,
                        help="Risk-aversion constant in Y(0) = -E[X] + c*sqrt(Var[X]).")
    parser.add_argument("--seed", type=int, default=1,
                        help="Random seed for path generation.")
    args = parser.parse_args()

    # Disable GPU (CPU is sufficient for this network size)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    from envs import TradingEnv
    from ddpg_per import DDPG

    env = TradingEnv(
        continuous_action_flag=True,
        sabr_flag=False,
        dg_random_seed=args.seed,
        init_ttm=args.init_ttm,
        trade_freq=args.trade_freq,
        spread=args.spread,
        num_contract=1,
        num_sim=args.num_sim,
        option_type=args.option_type,
    )

    ddpg = DDPG(env)
    ddpg.ra_c = args.ra_c  # override default if user passed a value

    if args.load_tag != "":
        print(f"Warm-starting from {args.model_dir}/ddpg_actor_{args.load_tag}.weights.h5")
        ddpg.actor.load_weights(f"{args.model_dir}/ddpg_actor_{args.load_tag}.weights.h5")
        ddpg.actor_hat.set_weights(ddpg.actor.get_weights())
        ddpg.critic_Q_ex.load_weights(f"{args.model_dir}/ddpg_critic_Q_ex_{args.load_tag}.weights.h5")
        ddpg.critic_Q_ex_hat.set_weights(ddpg.critic_Q_ex.get_weights())
        ddpg.critic_Q_ex2.load_weights(f"{args.model_dir}/ddpg_critic_Q_ex2_{args.load_tag}.weights.h5")
        ddpg.critic_Q_ex2_hat.set_weights(ddpg.critic_Q_ex2.get_weights())

    # Redirect model saves to the chosen directory
    import ddpg_per as _ddpg_module
    original_save = ddpg.actor.save_weights.__func__ if hasattr(ddpg.actor.save_weights, '__func__') else None

    # Monkey-patch the model directory used inside DDPG.train()
    # train() always saves to "model/ddpg_actor_<tag>.weights.h5"; we create a
    # symlink or just tell the user to rename. Simpler: override model_dir on
    # the ddpg object so train() can pick it up.
    ddpg._model_dir = args.model_dir
    os.makedirs(args.model_dir, exist_ok=True)

    print(f"\nTraining {args.option_type} | model_dir={args.model_dir} | "
          f"episodes={args.episodes} | spread={args.spread} | ra_c={args.ra_c}\n")

    history = _train(ddpg, args.episodes, args.model_dir)
    # Name the history file after the model_dir so parallel/variant runs of the
    # same option type (e.g. zero-cost diagnostics) don't clobber each other.
    hist_name = f"ddpg_{os.path.basename(args.model_dir.rstrip('/'))}.csv"
    ddpg.save_history(history, hist_name)
    print(f"Done. History saved to history/{hist_name}")


def _train(ddpg, episode, model_dir):
    """Like DDPG.train() but saves weights to model_dir instead of 'model/'."""
    import numpy as np
    import os

    os.makedirs(model_dir, exist_ok=True)
    history = {"episode": [], "episode_w_T": [], "loss_ex": [], "loss_ex2": []}
    loss_ex = 0.0
    loss_ex2 = 0.0

    for i in range(episode):
        observation = ddpg.env.reset()
        done = False
        y_action = np.empty(0, dtype=float)
        reward_store = np.empty(0)
        ddpg.t = i

        while not done:
            x = np.array(observation).reshape(1, -1)
            action, _, _ = ddpg.egreedy_action(x)
            observation, reward, done, info = ddpg.env.step(action)
            y_action = np.append(y_action, action)
            reward_store = np.append(reward_store, reward)
            ddpg.remember(x[0], action, reward, observation, done)
            if len(ddpg.replay_buffer) > ddpg.batch_size:
                X1, X2, y_ex, y_ex2, weights = ddpg.process_batch(ddpg.batch_size)
                loss_ex, loss_ex2 = ddpg.update_model(X1, X2, y_ex, y_ex2, weights)
                ddpg.update_target_model()

        ddpg.update_epsilon()

        if i % 1000 == 0 and i != 0:
            w_T = float(np.sum(reward_store))
            history["episode"].append(i)
            history["episode_w_T"].append(w_T)
            history["loss_ex"].append(loss_ex)
            history["loss_ex2"].append(loss_ex2)

            path_row = info["path_row"]
            tag = str(int(i / 1000))
            print(f"episode: {i} | w_T: {w_T:.3f} | loss_ex: {loss_ex:.3f} | "
                  f"loss_ex2: {loss_ex2:.3f} | eps: {ddpg.epsilon:.2f}")
            with np.printoptions(precision=2, suppress=True):
                print(f"  actions: {y_action}")
                print(f"  deltas:  {ddpg.env.delta_path[path_row] * 100}")

            ddpg.actor.save_weights(f"{model_dir}/ddpg_actor_{tag}.weights.h5")
            ddpg.critic_Q_ex.save_weights(f"{model_dir}/ddpg_critic_Q_ex_{tag}.weights.h5")
            ddpg.critic_Q_ex2.save_weights(f"{model_dir}/ddpg_critic_Q_ex2_{tag}.weights.h5")

    ddpg.actor.save_weights(f"{model_dir}/ddpg_actor.weights.h5")
    ddpg.critic_Q_ex.save_weights(f"{model_dir}/ddpg_critic_Q_ex.weights.h5")
    ddpg.critic_Q_ex2.save_weights(f"{model_dir}/ddpg_critic_Q_ex2.weights.h5")
    return history


if __name__ == "__main__":
    main()
