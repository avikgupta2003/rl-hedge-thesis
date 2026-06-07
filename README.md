# Deep Hedging of Exotic Options with Reinforcement Learning

A model-free reinforcement-learning approach to hedging exotic options under
transaction costs. A DDPG agent with a mean–variance objective is trained to
hedge European, digital (cash-or-nothing), and arithmetic Asian options, and
compared against the Black–Scholes delta hedge across a range of risk-aversion
levels. Final-year MSci research project, Department of Mathematics, Imperial
College London (2025–26).

## Provenance and attribution

This project builds on the open-source repository
[tdmdal/rl-hedge-2019](https://github.com/tdmdal/rl-hedge-2019), a TensorFlow-1
implementation of the deep-hedging agent of Cao, Chen, Hull and Poulos,
*Deep Hedging of Derivatives Using Reinforcement Learning* (Journal of Financial
Data Science, 2021). That repository provided the baseline DDPG agent with
prioritised experience replay and the European-call trading environment. The
prioritised-replay code (`replay_buffer.py`, `segment_tree.py`) derives in turn
from OpenAI Baselines, as noted in those files.

**Adapted from the baseline (modified):**
`ddpg_per.py` (ported TF1 → TF2/Keras; mean–variance twin critics),
`envs.py` (digital and Asian payoffs, valuation/reward logic, running-average
state augmentation), `utils.py` (closed-form digital pricing/deltas and the
seasoned geometric Kemna–Vorst Asian proxy), and the helper modules
`replay_buffer.py`, `drl.py`, `schedules.py`, `segment_tree.py`, `ddpg_test.py`.

**Written by me:**
`train.py` (training entry point), `evaluate.py` (out-of-sample evaluation and
risk metrics), `plot_results.py`, `make_grids.py`, `extra_plots.py` (diagnostic
and risk-aversion-sweep plots), and `sweep_checkpoints.py` (checkpoint selection).

## Requirements

Python 3.10+ with `tensorflow`, `numpy`, `scipy`, `gym`, `pandas`, and
`matplotlib`.

## Usage

The pipeline is train → select checkpoint → evaluate → plot. Example for the
digital cash-or-nothing at 1% cost and risk aversion 1.5:

```bash
# 1. Train (checkpoints every 1000 episodes)
python train.py --option_type digital_cash --model_dir model_dc \
    --episodes 50001 --spread 0.01 --ra_c 1.5

# 2. Select the best converged checkpoint
python sweep_checkpoints.py --model_dir model_dc --option_type digital_cash \
    --tags 40,45,49 --ra_c 1.5 --spread 0.01

# 3. Evaluate out-of-sample on the held-out seed
python evaluate.py --model_dir model_dc --tag 49 --option_type digital_cash \
    --spread 0.01 --ra_c 1.5 --save_arrays --out results/dc.json

# 4. Produce the diagnostic plots
python plot_results.py --stem results/dc --option_name "Digital Cash-or-Nothing" \
    --option_type digital_cash --hedge_grid --wealth_vs_payoff --policy_heatmap \
    --model_dir model_dc --tag 49
```

Supported `--option_type` values: `european_call`, `digital_cash`,
`digital_asset`, `asian`.
