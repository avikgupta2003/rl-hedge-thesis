""" Utility Functions """
import random

import numpy as np
from scipy.stats import norm

random.seed(1)

def brownian_sim(num_path, num_period, mu, std, init_p, dt):
    z = np.random.normal(size=(num_path, num_period))

    a_price = np.zeros((num_path, num_period))
    a_price[:, 0] = init_p

    for t in range(num_period - 1):
        a_price[:, t + 1] = a_price[:, t] * np.exp(
            (mu - (std ** 2) / 2) * dt + std * np.sqrt(dt) * z[:, t]
        )
    return a_price


# BSM Call Option Pricing Formula & BS Delta formula
# T here is time to maturity
def bs_call(iv, T, S, K, r, q):
    d1 = (np.log(S / K) + (r - q + iv * iv / 2) * T) / (iv * np.sqrt(T))
    d2 = d1 - iv * np.sqrt(T)
    bs_price = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    bs_delta = np.exp(-q * T) * norm.cdf(d1)
    return bs_price, bs_delta


def get_sim_path(M, freq, np_seed, num_sim):
    """ Return simulated data: a tuple of three arrays
        M: initial time to maturity
        freq: trading freq in unit of day, e.g. freq=2: every 2 day; freq=0.5 twice a day;
        np_seed: numpy random seed
        num_sim: number of simulation path

        1) asset price paths (num_path x num_period)
        2) option price paths (num_path x num_period)
        3) delta (num_path x num_period)
    """
    # set the np random seed
    np.random.seed(np_seed)

    # Trading Freq per day; passed from function parameter
    # freq = 2

    # Annual Trading Day
    T = 250

    # Simulation Time Step
    dt = 0.004 * freq

    # Option Day to Maturity; passed from function parameter
    # M = 60

    # Number of period
    num_period = int(M / freq)

    # Number of simulations; passed from function parameter
    # num_sim = 1000000

    # Annual Return
    mu = 0.05

    # Annual Volatility
    vol = 0.2

    # Initial Asset Value
    S = 100

    # Option Strike Price
    K = 100

    # Annual Risk Free Rate
    r = 0

    # Annual Dividend
    q = 0

    # asset price 2-d array
    print("1. generate asset price paths")
    a_price = brownian_sim(num_sim, num_period + 1, mu, vol, S, dt)

    # time to maturity "rank 1" array: e.g. [M, M-1, ..., 0]
    ttm = np.arange(M, -freq, -freq)

    # BS price 2-d array and bs delta 2-d array
    print("2. generate BS price and delta")
    bs_price, bs_delta = bs_call(vol, ttm / T, a_price, K, r, q)

    print("simulation done!")

    return a_price, bs_price, bs_delta


def sabr_sim(num_path, num_period, mu, std, init_p, dt, rho, beta, volvol):
    qs = np.random.normal(size=(num_path, num_period))
    qi = np.random.normal(size=(num_path, num_period))
    qv = rho * qs + np.sqrt(1 - rho * rho) * qi

    vol = np.zeros((num_path, num_period))
    vol[:, 0] = std

    a_price = np.zeros((num_path, num_period))
    a_price[:, 0] = init_p

    for t in range(num_period - 1):
        gvol = vol[:, t] * (a_price[:, t] ** (beta - 1))
        a_price[:, t + 1] = a_price[:, t] * np.exp(
            (mu - (gvol ** 2) / 2) * dt + gvol * np.sqrt(dt) * qs[:, t]
        )
        vol[:, t + 1] = vol[:, t] * np.exp(
            -volvol * volvol * 0.5 * dt + volvol * qv[:, t] * np.sqrt(dt)
        )

    return a_price, vol


def sabr_implied_vol(vol, T, S, K, r, q, beta, volvol, rho):

    F = S * np.exp((r - q) * T)
    x = (F * K) ** ((1 - beta) / 2)
    y = (1 - beta) * np.log(F / K)
    A = vol / (x * (1 + y * y / 24 + y * y * y * y / 1920))
    B = 1 + T * (
        ((1 - beta) ** 2) * (vol * vol) / (24 * x * x)
        + rho * beta * volvol * vol / (4 * x)
        + volvol * volvol * (2 - 3 * rho * rho) / 24
    )
    Phi = (volvol * x / vol) * np.log(F / K)
    Chi = np.log((np.sqrt(1 - 2 * rho * Phi + Phi * Phi) + Phi - rho) / (1 - rho))

    SABRIV = np.where(F == K, vol * B / (F ** (1 - beta)), A * B * Phi / Chi)

    return SABRIV


def bartlett(sigma, T, S, K, r, q, ds, beta, volvol, rho):

    dsigma = ds * volvol * rho / (S ** beta)

    vol1 = sabr_implied_vol(sigma, T, S, K, r, q, beta, volvol, rho)
    vol2 = sabr_implied_vol(sigma + dsigma, T, S + ds, K, r, q, beta, volvol, rho)

    bs_price1, _ = bs_call(vol1, T, S, K, r, q)
    bs_price2, _ = bs_call(vol2, T, S+ds, K, r, q)

    b_delta = (bs_price2 - bs_price1) / ds

    return b_delta

def bs_call(iv, T, S, K, r, q):
    d1 = (np.log(S / K) + (r - q + iv * iv / 2) * T) / (iv * np.sqrt(T))
    d2 = d1 - iv * np.sqrt(T)
    bs_price = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    bs_delta = np.exp(-q * T) * norm.cdf(d1)
    return bs_price, bs_delta


# -----------------------------------------------------------------------
# Digital option pricing (exact, Q = 1 per share)
# -----------------------------------------------------------------------

def digital_cash_call(S, K, T, r, vol):
    """Digital cash-or-nothing call: pays 1 if S_T > K.
    All arguments broadcast as numpy arrays. T=0 is handled gracefully."""
    S = np.asarray(S, dtype=float)
    T = np.asarray(T, dtype=float)
    safe_T = np.where(T > 0, T, np.nan)
    d2 = (np.log(S / K) + (r - vol * vol / 2) * safe_T) / (vol * np.sqrt(safe_T))
    price = np.exp(-r * T) * norm.cdf(d2)
    delta = np.exp(-r * T) * norm.pdf(d2) / (S * vol * np.sqrt(safe_T))
    price = np.where(T > 0, price, (S > K).astype(float))
    delta = np.where(T > 0, delta, 0.0)
    return price, delta


def digital_asset_call(S, K, T, r, vol):
    """Digital asset-or-nothing call: pays S_T if S_T > K.
    All arguments broadcast as numpy arrays. T=0 is handled gracefully."""
    S = np.asarray(S, dtype=float)
    T = np.asarray(T, dtype=float)
    safe_T = np.where(T > 0, T, np.nan)
    d1 = (np.log(S / K) + (r + vol * vol / 2) * safe_T) / (vol * np.sqrt(safe_T))
    price = S * norm.cdf(d1)  # q = 0
    # delta = N(d1) + N'(d1) / (vol * sqrt(T))  [q = 0]
    delta = norm.cdf(d1) + norm.pdf(d1) / (vol * np.sqrt(safe_T))
    price = np.where(T > 0, price, S * (S > K).astype(float))
    delta = np.where(T > 0, delta, 0.0)
    return price, delta


# -----------------------------------------------------------------------
# Geometric (Kemna-Vorst) Asian call proxy
# -----------------------------------------------------------------------

def geometric_asian_call(S, K, T_remaining, r, vol, n_steps):
    """Geometric average Asian call (Kemna-Vorst) with n_steps remaining
    discrete observations evenly spaced over T_remaining years.
    S and T_remaining can be numpy arrays; n_steps is a scalar integer.
    Returns (price, delta) where delta = dPrice/dS_current.
    At n_steps <= 0: returns zeros (expired)."""
    S = np.asarray(S, dtype=float)
    T_remaining = np.asarray(T_remaining, dtype=float)
    n = int(n_steps)
    if n <= 0:
        return np.zeros_like(S), np.zeros_like(S)

    # Variance of ln(G_n): sigma_g^2 = sigma^2 * T * (n+1)(2n+1) / (6 n^2)
    sig2_g = vol * vol * T_remaining * (n + 1) * (2 * n + 1) / (6 * n * n)
    sig_g = np.sqrt(np.maximum(sig2_g, 1e-12))

    # log(E[G_n] / S):  drift from (r - sigma^2/2) * T * (n+1)/(2n) + sig2_g/2
    log_A = (r - vol * vol / 2) * T_remaining * (n + 1) / (2 * n) + sig2_g / 2

    # BS-style formula: C = e^{-rT} * [E[G_n]*N(h1) - K*N(h2)]
    h1 = (np.log(S / K) + log_A + sig2_g / 2) / sig_g
    h2 = h1 - sig_g

    E_Gn = S * np.exp(log_A)
    disc = np.exp(-r * T_remaining)
    price = disc * (E_Gn * norm.cdf(h1) - K * norm.cdf(h2))

    # delta = dC/dS = e^{-rT} * exp(log_A) * N(h1)  (N' terms cancel)
    delta = disc * np.exp(log_A) * norm.cdf(h1)

    return price, delta


def seasoned_geometric_asian_call(S_k, cum_log_sum, M_total, m, dt, r, vol, K):
    """Geometric-average Asian call SEASONED on the path so far (Kemna-Vorst).

    Unlike geometric_asian_call (which prices a *fresh* option starting now),
    this conditions on the average already accumulated, so the value and delta
    correctly reflect that part of the average is locked in.

    Parameters
    ----------
    S_k         : array (num_sim,) current spot S_{t_k}.
    cum_log_sum : array (num_sim,) running sum of log-prices  sum_{i=0..k} ln S_i.
    M_total     : int, total number of averaging observations over the life
                  (= num_period + 1, indices 0..num_period).
    m           : int, number of FUTURE observations not yet fixed (= num_period - k).
    dt          : float, year fraction between observations.
    r, vol, K   : risk-free rate, volatility, strike.

    Returns (price, delta) with delta = dPrice/dS_k.  At m <= 0 (maturity) the
    geometric average G_T is fully determined, price = (G_T - K)^+, delta = 0.
    """
    S_k = np.asarray(S_k, dtype=float)
    cum = np.asarray(cum_log_sum, dtype=float)

    if m <= 0:
        G_T = np.exp(cum / M_total)
        return np.maximum(G_T - K, 0.0), np.zeros_like(S_k)

    # ln G_T = (1/M_total) [ already-fixed logs + future logs ].  Each future
    # log price = ln S_k + (r - vol^2/2) j dt + vol (W_{k+j} - W_k), so ln G_T
    # is Gaussian.  a = m/M_total is the *effective exposure* of the average to
    # the current spot: it decays to 0 as the option seasons (m -> 0).
    a = m / M_total
    T_rem = m * dt

    drift = (r - 0.5 * vol * vol) * dt * (m * (m + 1) / 2.0)
    mu = (cum + m * np.log(S_k) + drift) / M_total
    s2 = (vol * vol / (M_total * M_total)) * dt * (m * (m + 1) * (2 * m + 1) / 6.0)
    s = np.sqrt(np.maximum(s2, 1e-300))

    F = np.exp(mu + 0.5 * s2)                 # E[G_T | F_{t_k}]
    d1 = (mu - np.log(K) + s2) / s
    d2 = d1 - s
    disc = np.exp(-r * T_rem)

    price = disc * (F * norm.cdf(d1) - K * norm.cdf(d2))
    # dPrice/dS_k: the N'(.) terms cancel exactly as in Black-Scholes, leaving
    delta = a * disc * F * norm.cdf(d1) / S_k
    return price, delta


# -----------------------------------------------------------------------
# Simulation path generators for new option types
# -----------------------------------------------------------------------

def _base_sim_params():
    """Return the shared simulation constants."""
    return dict(
        T_annual=250, dt_scale=0.004,
        mu=0.05, vol=0.2, S=100.0, K=100.0, r=0.0, q=0.0,
    )


def get_sim_path_digital_cash(M, freq, np_seed, num_sim):
    """Same GBM paths as get_sim_path but with digital cash-or-nothing
    (Q=1 per share) option prices and deltas.
    Returns (a_price, option_price_path, delta_path)."""
    np.random.seed(np_seed)
    p = _base_sim_params()
    T, dt = p['T_annual'], p['dt_scale'] * freq
    num_period = int(M / freq)

    print("1. generate asset price paths")
    a_price = brownian_sim(num_sim, num_period + 1, p['mu'], p['vol'], p['S'], dt)

    ttm_days = np.arange(M, -freq, -freq)          # shape (num_period+1,)
    ttm_years = ttm_days / T                        # broadcast-ready

    print("2. generate digital-cash prices and deltas")
    option_price_path, delta_path = digital_cash_call(
        a_price, p['K'], ttm_years[np.newaxis, :], p['r'], p['vol']
    )
    print("simulation done!")
    return a_price, option_price_path, delta_path


def get_sim_path_digital_asset(M, freq, np_seed, num_sim):
    """Same GBM paths as get_sim_path but with digital asset-or-nothing
    option prices and deltas.
    Returns (a_price, option_price_path, delta_path)."""
    np.random.seed(np_seed)
    p = _base_sim_params()
    T, dt = p['T_annual'], p['dt_scale'] * freq
    num_period = int(M / freq)

    print("1. generate asset price paths")
    a_price = brownian_sim(num_sim, num_period + 1, p['mu'], p['vol'], p['S'], dt)

    ttm_days = np.arange(M, -freq, -freq)
    ttm_years = ttm_days / T

    print("2. generate digital-asset prices and deltas")
    option_price_path, delta_path = digital_asset_call(
        a_price, p['K'], ttm_years[np.newaxis, :], p['r'], p['vol']
    )
    print("simulation done!")
    return a_price, option_price_path, delta_path


def get_sim_path_asian(M, freq, np_seed, num_sim):
    """Same GBM paths as get_sim_path but with geometric-Asian (Kemna-Vorst)
    proxy prices and deltas as the analytic benchmark.
    Returns (a_price, option_price_path, delta_path)."""
    np.random.seed(np_seed)
    p = _base_sim_params()
    T, dt = p['T_annual'], p['dt_scale'] * freq
    num_period = int(M / freq)

    print("1. generate asset price paths")
    a_price = brownian_sim(num_sim, num_period + 1, p['mu'], p['vol'], p['S'], dt)

    # Running sum of log-prices along each path: cum_log[:, t] = sum_{i=0..t} ln S_i.
    # This is the "average accumulated so far" that seasons the benchmark.
    M_total = num_period + 1
    cum_log = np.cumsum(np.log(a_price), axis=1)

    option_price_path = np.zeros_like(a_price)
    delta_path = np.zeros_like(a_price)

    print("2. generate seasoned geometric-Asian proxy prices and deltas")
    for t in range(num_period + 1):
        m = num_period - t  # number of future (not-yet-fixed) observations
        option_price_path[:, t], delta_path[:, t] = seasoned_geometric_asian_call(
            a_price[:, t], cum_log[:, t], M_total, m, dt, p['r'], p['vol'], p['K']
        )

    print("simulation done!")
    return a_price, option_price_path, delta_path


def get_sim_path_sabr(M, freq, np_seed, num_sim):
    """ Return simulated data: a tuple of four arrays
        M: initial time to maturity
        freq: trading freq in unit of day, e.g. freq=2: every 2 day; freq=0.5 twice a day;
        np_seed: numpy random seed
        num_sim: number of simulation path

        1) asset price paths (num_path x num_period)
        2) option price paths (num_path x num_period)
        3) bs delta (num_path x num_period)
        4) bartlett delta (num_path x num_period)
    """
    # set the np random seed
    np.random.seed(np_seed)

    # Trading Freq per day; passed from function parameter
    # freq = 2

    # Annual Trading Day
    T = 250

    # Simulation Time Step
    dt = 0.004 * freq

    # Option Day to Maturity; passed from function parameter
    # M = 60

    # Number of period
    num_period = int(M / freq)

    # Number of simulations; passed from function parameter
    # num_sim = 1000000

    # Annual Return
    mu = 0.05

    # Annual Volatility
    vol = 0.2

    # Initial Asset Value
    S = 100

    # Option Strike Price
    K = 100

    # Annual Risk Free Rate
    r = 0

    # Annual Dividend
    q = 0

    # SABR parameters
    beta = 1
    rho = -0.4
    volvol = 0.6
    ds = 0.001

    # asset price 2-d array; sabr_vol
    print("1. generate asset price paths (sabr)")
    a_price, sabr_vol = sabr_sim(
        num_sim, num_period + 1, mu, vol, S, dt, rho, beta, volvol
    )

    # time to maturity "rank 1" array: e.g. [M, M-1, ..., 0]
    ttm = np.arange(M, -freq, -freq)

    # BS price 2-d array and bs delta 2-d array
    print("2. generate BS price, BS delta, and Bartlett delta")

    # sabr implied vol
    implied_vol = sabr_implied_vol(
        sabr_vol, ttm / T, a_price, K, r, q, beta, volvol, rho
    )

    bs_price, bs_delta = bs_call(implied_vol, ttm / T, a_price, K, r, q)

    bartlett_delta = bartlett(sabr_vol, ttm / T, a_price, K, r, q, ds, beta, volvol, rho)

    print("simulation done!")

    return a_price, bs_price, bs_delta, bartlett_delta
