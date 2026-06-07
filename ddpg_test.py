import os

from ddpg_per import DDPG
from envs import TradingEnv


if __name__ == "__main__":

    # disable GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    # what to test
    delta_action_test = False
    bartlett_action_test = False

    # which weights snapshot to load (e.g. "6", "49", or "" for final)
    tag = "6"

    # Match the env settings used during training
    env_test = TradingEnv(
        continuous_action_flag=True,
        sabr_flag=False,
        dg_random_seed=2,
        spread=0.01,
        num_contract=1,
        init_ttm=20,
        trade_freq=1,
        num_sim=100001,
    )

    ddpg_test = DDPG(env_test, test_mode=True)

    print("\n\n***")
    if delta_action_test:
        print("Testing delta actions.")
    else:
        print("Testing agent actions.")
        if tag == "":
            print("testing the model saved at the end of the training.")
        else:
            print("Testing model saved at " + tag + "K episode.")
        ddpg_test.load(tag=tag)

    # ddpg_test.test(100001, delta_flag=delta_action_test, bartlett_flag=bartlett_action_test)

    # Sweep over snapshots to find best checkpoint:
    for i in range(1, 51):
        tag = str(i)
        print("****** ", tag)
        ddpg_test.load(tag=tag)
        ddpg_test.test(3001, delta_flag=delta_action_test)