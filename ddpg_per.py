import os
import numpy as np
import tensorflow as tf

from tensorflow.keras.layers import Input, Dense, Lambda, concatenate, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

from drl import DRL
from envs import TradingEnv
from replay_buffer import PrioritizedReplayBuffer
from schedules import LinearSchedule


class DDPG(DRL):
    """
    Deep Deterministic Policy Gradient (TF2 / Keras compatible).

    Notes on the modernisation vs the original TF1 version:
      - No more K.get_session / tf.placeholder / sess.run.
      - Actor is updated via tf.GradientTape (replaces the manual
        dq/da * da/dparams chain rule).
      - The risk-adjusted Q clamp uses tf.maximum (not K.max, which
        was a bug: K.max with axis=0 reduces, it doesn't clamp).
      - test_mode skips allocating the replay buffer.
    """

    def __init__(self, env, test_mode=False):
        super(DDPG, self).__init__()

        self.env = env
        self.test_mode = test_mode
        self.upper_bound = self.env.action_space.high[0]
        self.lower_bound = self.env.action_space.low[0]

        # Soft target update rate
        self.TAU = 0.00001

        # Learning rates (5e-5 for 2nd round retry)
        self.actor_lr = 5e-5
        self.critic_lr = 5e-5

        # Risk aversion constant
        self.ra_c = 1.5

        # Numerical stability floor on variance before sqrt.
        # Stops the sqrt gradient from blowing up at zero variance.
        self.var_eps = 1e-6

        # Online networks
        self.actor = self._build_actor()
        self.critic_Q_ex, self.critic_Q_ex2, self.critic_Q = self._build_critic()
        self.critic_Q.summary()

        # Target networks (separate instances, weights synced)
        self.actor_hat = self._build_actor()
        self.actor_hat.set_weights(self.actor.get_weights())

        self.critic_Q_ex_hat, self.critic_Q_ex2_hat, self.critic_Q_hat = self._build_critic()
        self.critic_Q_ex_hat.set_weights(self.critic_Q_ex.get_weights())
        self.critic_Q_ex2_hat.set_weights(self.critic_Q_ex2.get_weights())

        # Compile critics here (was previously done inside the builder).
        # The actor is NOT compiled because it's trained via GradientTape.
        self.critic_Q_ex.compile(loss="mse", optimizer=Adam(learning_rate=self.critic_lr))
        self.critic_Q_ex2.compile(loss="mse", optimizer=Adam(learning_rate=self.critic_lr))

        # Dedicated optimizer for the actor's GradientTape updates
        self.actor_optimizer = Adam(learning_rate=self.actor_lr)

        # Epsilon greedy exploration
        self.epsilon = 0.3
        self.epsilon_decay = 0.99994
        self.epsilon_min = 0.1

        # Replay buffer (skip in test mode to save memory)
        if not self.test_mode:
            buffer_size = 600000
            prioritized_replay_alpha = 0.6
            self.replay_buffer = PrioritizedReplayBuffer(
                buffer_size, alpha=prioritized_replay_alpha
            )

            prioritized_replay_beta0 = 0.4
            prioritized_replay_beta_iters = 50001
            self.beta_schedule = LinearSchedule(
                prioritized_replay_beta_iters,
                initial_p=prioritized_replay_beta0,
                final_p=1.0,
            )

        self.prioritized_replay_eps = 1e-6
        self.t = None
        self.batch_size = 128

    # ------------------------------------------------------------------
    # Model builders
    # ------------------------------------------------------------------
    def _build_actor(self):
        inputs = Input(shape=(self.env.num_state,))

        x = BatchNormalization()(inputs)

        x = Dense(32, activation="relu")(x)
        x = BatchNormalization()(x)

        x = Dense(64, activation="relu")(x)
        x = BatchNormalization()(x)

        x = Dense(1, activation="sigmoid")(x)

        # Scale sigmoid output to match the environment's action space upper bound.
        # For most options this is num_contract * 100 = 100 shares.
        # For digital_asset it is 5000 shares (to cover the ~3000-share delta peak).
        scale = float(self.env.action_space.high[0])
        output = Lambda(lambda z: z * scale)(x)

        model = Model(inputs=inputs, outputs=output)
        return model

    def _build_critic(self):
        s_inputs = Input(shape=(self.env.num_state,))
        a_inputs = Input(shape=(1,))

        x = concatenate([s_inputs, a_inputs])
        x = BatchNormalization()(x)

        # Q_ex branch (estimates E[X])
        x1 = Dense(32, activation="relu")(x)
        x1 = BatchNormalization()(x1)
        x1 = Dense(64, activation="relu")(x1)
        x1 = BatchNormalization()(x1)
        output1 = Dense(1, activation="linear")(x1)
        model_Q_ex = Model(inputs=[s_inputs, a_inputs], outputs=output1)

        # Q_ex2 branch (estimates E[X^2])
        x2 = Dense(32, activation="relu")(x)
        x2 = BatchNormalization()(x2)
        x2 = Dense(64, activation="relu")(x2)
        x2 = BatchNormalization()(x2)
        output2 = Dense(1, activation="linear")(x2)
        model_Q_ex2 = Model(inputs=[s_inputs, a_inputs], outputs=output2)

        # Risk adjusted: Q = E[X] - c * sqrt(Var[X]),  Var = E[X^2] - E[X]^2
        # Clamp variance >= var_eps (NOT 0) to keep sqrt's gradient finite.
        ra_c = self.ra_c
        var_eps = self.var_eps

        def risk_adjust(o):
            mean, second_moment = o
            variance = second_moment - tf.square(mean)
            variance = tf.maximum(variance, var_eps)
            return mean - ra_c * tf.sqrt(variance)

        output3 = Lambda(risk_adjust)([output1, output2])
        model_Q = Model(inputs=[s_inputs, a_inputs], outputs=output3)

        return model_Q_ex, model_Q_ex2, model_Q

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------
    def load(self, tag=""):
        """Load actor and the two raw moment critics for testing."""
        if tag == "":
            actor_file = "model/ddpg_actor.weights.h5"
            critic_Q_ex_file = "model/ddpg_critic_Q_ex.weights.h5"
            critic_Q_ex2_file = "model/ddpg_critic_Q_ex2.weights.h5"
        else:
            actor_file = "model/ddpg_actor_" + tag + ".weights.h5"
            critic_Q_ex_file = "model/ddpg_critic_Q_ex_" + tag + ".weights.h5"
            critic_Q_ex2_file = "model/ddpg_critic_Q_ex2_" + tag + ".weights.h5"

        if os.path.exists(actor_file):
            self.actor.load_weights(actor_file)
            self.actor_hat.load_weights(actor_file)
        if os.path.exists(critic_Q_ex_file):
            self.critic_Q_ex.load_weights(critic_Q_ex_file)
            self.critic_Q_ex_hat.load_weights(critic_Q_ex_file)
        if os.path.exists(critic_Q_ex2_file):
            self.critic_Q_ex2.load_weights(critic_Q_ex2_file)
            self.critic_Q_ex2_hat.load_weights(critic_Q_ex2_file)

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------
    # def egreedy_action(self, X):
    #     """Epsilon-greedy action. Note: uses self.env, not module-level env."""
    #     if np.random.rand() <= self.epsilon:
    #         action = self.env.action_space.sample()
    #     else:
    #         action = self.actor.predict(X, verbose=0)[0][0]
    #     return action, None, None
    def egreedy_action(self, X):
        """Epsilon-greedy action. Note: uses self.env, not module-level env."""
        if np.random.rand() <= self.epsilon:
            action = float(self.env.action_space.sample()[0])
        else:
            # Direct __call__ avoids the huge per-call overhead of .predict()
            # for batch-of-1 inference. Roughly 50-100x faster in tight loops.
            x_tensor = tf.convert_to_tensor(X, dtype=tf.float32)
            action = float(self.actor(x_tensor, training=False)[0, 0])
        return action, None, None
    def update_epsilon(self):
        if self.epsilon >= self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def remember(self, state, action, reward, next_state, done):
        self.replay_buffer.add(state, action, reward, next_state, done)

    # ------------------------------------------------------------------
    # Batch processing and target construction
    # ------------------------------------------------------------------
    def process_batch(self, batch_size):
        experience = self.replay_buffer.sample(
            batch_size, beta=self.beta_schedule.value(self.t)
        )
        (states, actions, rewards, next_states, dones, weights, batch_idxes) = experience

        actions = actions.reshape(-1, 1)
        rewards = rewards.reshape(-1, 1)
        dones = dones.reshape(-1, 1)

        # Direct model __call__ avoids the per-call Python overhead of .predict()
        ns = tf.convert_to_tensor(next_states, dtype=tf.float32)
        next_actions = self.actor_hat(ns, training=False).numpy()

        na = tf.convert_to_tensor(next_actions, dtype=tf.float32)
        q_ex_next = self.critic_Q_ex_hat([ns, na], training=False).numpy()
        q_ex2_next = self.critic_Q_ex2_hat([ns, na], training=False).numpy()

        target_q_ex = rewards + (1 - dones) * q_ex_next
        target_q_ex2 = rewards ** 2 + (1 - dones) * (
            2 * rewards * q_ex_next + q_ex2_next
        )

        # Use Q_ex2 TD error magnitude as priority signal
        s = tf.convert_to_tensor(states, dtype=tf.float32)
        a = tf.convert_to_tensor(actions, dtype=tf.float32)
        td_errors = self.critic_Q_ex2([s, a], training=False).numpy() - target_q_ex2
        new_priorities = (np.abs(td_errors) + self.prioritized_replay_eps).flatten()
        self.replay_buffer.update_priorities(batch_idxes, new_priorities)

        return states, actions, target_q_ex, target_q_ex2, weights

    # ------------------------------------------------------------------
    # Actor update via GradientTape (replaces TF1 placeholder/sess.run)
    # ------------------------------------------------------------------
    @tf.function
    def _train_actor_step(self, states):
        with tf.GradientTape() as tape:
            actions_pred = self.actor(states, training=True)
            q_values = self.critic_Q([states, actions_pred], training=False)
            # Maximise Q -> minimise -Q
            actor_loss = -tf.reduce_mean(q_values)
        grads = tape.gradient(actor_loss, self.actor.trainable_variables)
        self.actor_optimizer.apply_gradients(
            zip(grads, self.actor.trainable_variables)
        )
        return actor_loss

    def update_model(self, X1, X2, y1, y2, weights):
        weights = weights.flatten()

        # train_on_batch avoids the epoch/history overhead of .fit()
        loss_ex = float(self.critic_Q_ex.train_on_batch(
            [X1, X2], y1, sample_weight=weights
        ))
        loss_ex2 = float(self.critic_Q_ex2.train_on_batch(
            [X1, X2], y2, sample_weight=weights
        ))

        # Actor update
        states_tensor = tf.convert_to_tensor(X1, dtype=tf.float32)
        self._train_actor_step(states_tensor)

        return loss_ex, loss_ex2

    # ------------------------------------------------------------------
    # Soft target updates (Polyak averaging)
    # ------------------------------------------------------------------
    def update_target_model(self):
        for online, target in [
            (self.critic_Q_ex, self.critic_Q_ex_hat),
            (self.critic_Q_ex2, self.critic_Q_ex2_hat),
            (self.actor, self.actor_hat),
        ]:
            online_w = online.get_weights()
            target_w = target.get_weights()
            new_w = [
                self.TAU * o + (1 - self.TAU) * t
                for o, t in zip(online_w, target_w)
            ]
            target.set_weights(new_w)

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    def train(self, episode):
        history = {"episode": [], "episode_w_T": [], "loss_ex": [], "loss_ex2": []}

        os.makedirs("model", exist_ok=True)
        loss_ex = 0.0
        loss_ex2 = 0.0

        for i in range(episode):
            observation = self.env.reset()
            done = False

            y_action = np.empty(0, dtype=int)
            reward_store = np.empty(0)

            self.t = i

            while not done:
                x = np.array(observation).reshape(1, -1)

                action, _, _ = self.egreedy_action(x)

                observation, reward, done, info = self.env.step(action)

                y_action = np.append(y_action, action)
                reward_store = np.append(reward_store, reward)

                self.remember(x[0], action, reward, observation, done)

                if len(self.replay_buffer) > self.batch_size:
                    X1, X2, y_ex, y_ex2, weights = self.process_batch(self.batch_size)
                    loss_ex, loss_ex2 = self.update_model(X1, X2, y_ex, y_ex2, weights)
                    self.update_target_model()

            self.update_epsilon()

            if i % 1000 == 0 and i != 0:
                w_T = np.sum(reward_store)

                history["episode"].append(i)
                history["episode_w_T"].append(w_T)
                history["loss_ex"].append(loss_ex)
                history["loss_ex2"].append(loss_ex2)

                path_row = info["path_row"]
                print(info)
                print(
                    "episode: {} | episode final wealth: {:.3f} | loss_ex: {:.3f} | loss_ex2: {:.3f} | epsilon:{:.2f}".format(
                        i, w_T, loss_ex, loss_ex2, self.epsilon
                    )
                )

                with np.printoptions(precision=2, suppress=True):
                    print("episode: {} | rewards {}".format(i, reward_store))
                    print("episode: {} | actions taken {}".format(i, y_action))
                    print("episode: {} | deltas {}".format(i, self.env.delta_path[path_row] * 100))
                    print("episode: {} | stock price {}".format(i, self.env.path[path_row]))
                    print("episode: {} | option price {}\n".format(i, self.env.option_price_path[path_row] * 100))

                self.actor.save_weights("model/ddpg_actor_" + str(int(i / 1000)) + ".weights.h5")
                self.critic_Q_ex.save_weights("model/ddpg_critic_Q_ex_" + str(int(i / 1000)) + ".weights.h5")
                self.critic_Q_ex2.save_weights("model/ddpg_critic_Q_ex2_" + str(int(i / 1000)) + ".weights.h5")

        self.actor.save_weights("model/ddpg_actor.weights.h5")
        self.critic_Q_ex.save_weights("model/ddpg_critic_Q_ex.weights.h5")
        self.critic_Q_ex2.save_weights("model/ddpg_critic_Q_ex2.weights.h5")

        return history


if __name__ == "__main__":
    # disable GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    env = TradingEnv(
        continuous_action_flag=True, sabr_flag=False, dg_random_seed=1,
        init_ttm=20, trade_freq=1, spread=0.01, num_contract=1, num_sim=50002,
    )
    ddpg = DDPG(env)
    ddpg.load(tag="48")  # start from best Round 1 checkpoint

    history = ddpg.train(50001)
    ddpg.save_history(history, "ddpg.csv")

    # env_test = TradingEnv(
    #     continuous_action_flag=True, sabr_flag=False, dg_random_seed=2,
    #     init_ttm=20, trade_freq=1, spread=0.01, num_contract=1, num_sim=100001,
    # )
    # ddpg_test = DDPG(env_test, test_mode=True)
    # ddpg_test.load()
    # ddpg_test.test(100001)