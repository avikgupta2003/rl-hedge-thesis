"""A trading environment"""
import gym
from gym import spaces
from gym.utils import seeding

import numpy as np

from utils import (
    get_sim_path, get_sim_path_sabr,
    get_sim_path_digital_cash, get_sim_path_digital_asset,
    get_sim_path_asian,
)


class TradingEnv(gym.Env):
    """
    trading environment;
    """

    # trade_freq in unit of day, e.g 2: every 2 day; 0.5 twice a day;
    def __init__(self, cash_flow_flag=0, dg_random_seed=1, num_sim=500002, sabr_flag=False,
        continuous_action_flag=False, spread=0, init_ttm=5, trade_freq=1, num_contract=1,
        option_type="european_call"):

        self.option_type = option_type

        # simulated data: array of asset price, option price and delta paths (num_path x num_period)
        if sabr_flag:
            self.path, self.option_price_path, self.delta_path, self.bartlett_delta_path = get_sim_path_sabr(
                M=init_ttm, freq=trade_freq, np_seed=dg_random_seed, num_sim=num_sim)
        elif option_type == "digital_cash":
            self.path, self.option_price_path, self.delta_path = get_sim_path_digital_cash(
                M=init_ttm, freq=trade_freq, np_seed=dg_random_seed, num_sim=num_sim)
        elif option_type == "digital_asset":
            self.path, self.option_price_path, self.delta_path = get_sim_path_digital_asset(
                M=init_ttm, freq=trade_freq, np_seed=dg_random_seed, num_sim=num_sim)
        elif option_type == "asian":
            self.path, self.option_price_path, self.delta_path = get_sim_path_asian(
                M=init_ttm, freq=trade_freq, np_seed=dg_random_seed, num_sim=num_sim)
        else:
            self.path, self.option_price_path, self.delta_path = get_sim_path(
                M=init_ttm, freq=trade_freq, np_seed=dg_random_seed, num_sim=num_sim)

        # other attributes
        self.num_path = self.path.shape[0]

        # set num_period: initial time to maturity * daily trading freq + 1 (see get_sim_path() in utils.py)
        self.num_period = self.path.shape[1]
        # print("***", self.num_period)

        # time to maturity array
        self.ttm_array = np.arange(init_ttm, -trade_freq, -trade_freq)
        # print(self.ttm_array)

        # spread
        self.spread = spread

        # Reward mode. Accounting-P&L by default (small per-step increments,
        # well-conditioned critic); cash-flow only if explicitly requested.
        # The Asian uses P&L mode too: it now has a correct seasoned
        # option_price_path (step 1), so intermediate P&L is taken against that
        # geometric proxy price while terminal settlement uses the true
        # arithmetic payoff in _terminal_payoff. Forcing the Asian into
        # cash-flow mode was the cause of the ~2e12 critic-loss divergence.
        if cash_flow_flag == 1:
            self.step = self.step_cash_flow
        else:
            self.step = self.step_profit_loss

        self.num_contract = num_contract
        self.strike_price = 100

        # track the index of simulated path in use
        self.sim_episode = -1

        # track time step within an episode (it's step)
        self.t = None

        # running average state for Asian option
        self.running_sum = 0.0
        self.running_count = 0

        # action space
        # Digital asset-or-nothing delta = N(d1) + phi(d1)/(vol*sqrt(T)), which
        # reaches ~30/share near expiry ATM (3000 for a 100-share contract).
        # The actor must be able to output in that range, so we scale the action
        # space up by 50x for digital_asset to give comfortable headroom.
        if continuous_action_flag:
            _max_action = (num_contract * 100 * 50 if option_type == "digital_asset"
                           else num_contract * 100)
            self.action_space = spaces.Box(low=np.array([0]), high=np.array([_max_action]), dtype=np.float32)
        else:
            self.num_action = num_contract * 100 + 1
            self.action_space = spaces.Discrete(self.num_action)

        # Asian adds running average as a 4th state input
        self.num_state = 4 if option_type == "asian" else 3

        self.state = []

        # seed and start
        self.seed()
        # self.reset()

    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def reset(self):
        # repeatedly go through available simulated paths (if needed)
        self.sim_episode = (self.sim_episode + 1) % self.num_path

        self.t = 0

        price = self.path[self.sim_episode, self.t]
        position = 0
        ttm = self.ttm_array[self.t]

        if self.option_type == "asian":
            self.running_sum = float(price)
            self.running_count = 1
            self.state = [price, position, ttm, price]  # 4th element: running avg = S_0
        else:
            self.state = [price, position, ttm]

        return self.state

    def _terminal_payoff(self, price):
        """Per-share terminal payoff of the SHORT option position."""
        if self.option_type == "european_call":
            return max(price - self.strike_price, 0)
        elif self.option_type == "digital_cash":
            return 1.0 if price > self.strike_price else 0.0
        elif self.option_type == "digital_asset":
            return float(price) if price > self.strike_price else 0.0
        elif self.option_type == "asian":
            return max(self.running_sum / self.running_count - self.strike_price, 0)
        else:
            return max(price - self.strike_price, 0)

    def _build_state(self, price, position, ttm):
        if self.option_type == "asian":
            return [price, position, ttm, self.running_sum / self.running_count]
        return [price, position, ttm]

    def step_cash_flow(self, action):
        """cash flow period reward"""

        current_price = self.state[0]
        current_position = self.state[1]

        self.t = self.t + 1

        price = self.path[self.sim_episode, self.t]
        position = action
        ttm = self.ttm_array[self.t]

        # Update running average for Asian before building next state
        if self.option_type == "asian":
            self.running_sum += float(price)
            self.running_count += 1

        self.state = self._build_state(price, position, ttm)

        cash_flow = (-(position - current_position) * current_price
                     - np.abs(position - current_position) * current_price * self.spread)

        if self.t == self.num_period - 1:
            done = True
            reward = (cash_flow + price * position
                      - self._terminal_payoff(price) * self.num_contract * 100
                      - position * price * self.spread)
        else:
            done = False
            reward = cash_flow

        info = {"path_row": self.sim_episode}
        return self.state, reward, done, info

    def step_profit_loss(self, action):
        """profit loss period reward"""

        current_price = self.state[0]
        current_option_price = self.option_price_path[self.sim_episode, self.t]
        current_position = self.state[1]

        self.t = self.t + 1

        price = self.path[self.sim_episode, self.t]
        option_price = self.option_price_path[self.sim_episode, self.t]
        position = action
        ttm = self.ttm_array[self.t]

        # Update running average for Asian before building next state (the 4th
        # state element and the terminal payoff both read running_sum/count).
        if self.option_type == "asian":
            self.running_sum += float(price)
            self.running_count += 1

        self.state = self._build_state(price, position, ttm)

        reward = ((price - current_price) * position
                  - np.abs(current_position - position) * current_price * self.spread)

        if self.t == self.num_period - 1:
            done = True
            reward = (reward
                      - (self._terminal_payoff(price) - current_option_price) * self.num_contract * 100
                      - position * price * self.spread)
        else:
            done = False
            reward = reward - (option_price - current_option_price) * self.num_contract * 100

        info = {"path_row": self.sim_episode}
        return self.state, reward, done, info
