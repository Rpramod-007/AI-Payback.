"""
[v3: adds token-subsidy repricing (two-lab structure), customer value-per-dollar decomposition, two-clock race,
 Minsky financing states, J-curve crossover, circular-finance joint-failure metric]
Will the AI buildout pay back?  A four-question Monte Carlo
===========================================================
Investment under test: the 2026-2028 AI infrastructure capex cohort (Goldman-style plan).

Q1 BUILD   Can the planned gigawatts be powered and energized on time?
Q2 EARN    If built, does the cohort earn enough?  (revenue per GW x utilization vs cost)
Q3 HEADWINDS  Does it still earn enough after price squeeze, demand shock, policy, credit stress?
Q4 VALUE   Do customers extract more than $1 of value per $1 paid?  (this feeds back into demand)

Payback outcomes use the cohort's unlevered IRR (cash flows 2026-2038):
   NO PAYBACK      IRR < WACC
   PAYBACK, BELOW  WACC <= IRR < 15%   (pays back, but under the 15% ROIC Goldman uses as the underwriting hurdle)
   BEATS FORECAST  IRR >= 15%

Everything tagged [ASSUMPTION] is a prior chosen by the analyst, not an observed fact.
Anchors from research: cost/GW $35-60B (Bernstein, BCG $42B, Huang $50-60B); revenue/GW ~$10-13B
(OpenAI realized ~$10B; SemiAnalysis rental ~$12B; BCG needs ~$15B/GW to cover costs + returns);
18 GW installed AI capacity in 2025 (BCG); Goldman US DC additions 18/28/52 GW (2026/27/28);
capex 2026 $800B, 2027 GS $1.2T (consensus $1.1T), 2028 GS $1.4T.
"""
import json
import numpy as np
import pandas as pd

T0, NY = 2026, 13                 # cash-flow years 2026..2038
TAX = 0.21
GDP26, GDP_G = 31000.0, 0.045     # [ASSUMPTION] US nominal GDP $B and growth
US_SHARE = 0.70                   # [ASSUMPTION] share of AI value accruing in the US economy
US_ELEC_TWH = 4200.0              # [ASSUMPTION] US annual electricity use, TWh
LEGACY_GW = 18.0                  # BCG: installed AI capacity 2025


def tri_ppf(u, a, c, b):
    fc = (c - a) / (b - a)
    return np.where(u < fc, a + np.sqrt(u * (b - a) * (c - a)), b - np.sqrt((1 - u) * (b - a) * (b - c)))


POWER_RANGE = [(7, 10, 13), (10, 17, 26), (15, 26, 38), (20, 32, 45), (20, 32, 45), (20, 32, 45)]  # AI-ready GW/yr


def default_cfg():
    return dict(D0_median=150.0, B1_median=1.90, p_shock=0.25, p_policy=0.35, p_cred=0.25,
                M_median=1.15, M_sigma=0.55, Y_median=14.0, Y_sigma=0.50)


def draw(n, rng, cfg):
    p = {}
    p['alpha'] = rng.uniform(0.60, 0.80, n)
    p['c27'] = rng.normal(1150, 100, n); p['c28'] = rng.normal(1300, 150, n)
    p['cost_gw'] = rng.triangular(35, 45, 60, n)
    p['gpu_share'] = rng.uniform(0.40, 0.65, n)
    p['nu'] = rng.random(n)                                   # grid luck (common across years)
    p['nu_noise'] = rng.normal(0, 0.12, (n, 6))
    p['cancel'] = rng.uniform(0.0, 0.20, n)
    p['rho'] = rng.uniform(0.3, 1.0, n)                       # continuation of builds after 2028
    p['pol_delay'] = rng.uniform(0.05, 0.15, n)
    p['D0'] = rng.lognormal(np.log(cfg['D0_median']), 0.25, n)
    p['B1'] = rng.lognormal(np.log(cfg['B1_median']), 0.20, n)
    p['decay'] = rng.uniform(0.50, 0.85, n)
    p['defl'] = rng.uniform(0.20, 0.60, n)
    p['eps'] = rng.uniform(0.70, 1.40, n)
    p['shock'] = rng.random(n) < cfg['p_shock']
    p['shock_year'] = rng.integers(2027, 2030, n)
    p['shock_mult'] = rng.uniform(0.30, 0.70, n)
    p['tam'] = rng.lognormal(np.log(2500.0), 0.40, n)
    p['M'] = rng.lognormal(np.log(cfg['M_median']), cfg['M_sigma'], n)   # customer $ value per $1 paid
    p['phi'] = rng.uniform(0.40, 0.75, n)                      # compute (incl. training) share of lab revenue
    p['so0'] = np.full(n, 0.30); p['so_end'] = rng.uniform(0.35, 0.75, n)   # open-weight share of tokens
    p['w_weak'] = rng.uniform(0.35, 0.55, n)                   # share of compute demand from the loss-making lab
    p['k_w'] = rng.lognormal(np.log(cfg.get('kw_median', 1.35)), 0.30, n)   # [ASSUMPTION] weak-lab cost/revenue ratio at 2028 volume, current prices
    p['k_s'] = rng.lognormal(np.log(cfg.get('ks_median', 0.92)), 0.15, n)   # [ASSUMPTION] strong-lab cost/revenue ratio
    p['w_pass'] = rng.uniform(0.2, 0.9, n)                     # share of price gap that competition lets labs pass through
    p['rep_year'] = rng.integers(2027, 2030, n)
    p['gamma'] = rng.uniform(0.02, 0.12, n)                    # J-curve: annual improvement in customer value per $
    p['tau_s'] = rng.uniform(0.30, 0.70, n)                    # tokens as share of customer's total AI cost
    p['fd'] = rng.uniform(0.35, 0.55, n)                       # debt share of cohort capex
    p['spread0'] = rng.uniform(0.012, 0.022, n)
    p['Y'] = rng.lognormal(np.log(cfg['Y_median']), cfg['Y_sigma'], n)   # $B revenue / GW-yr, 2026 vintage
    p['eta'] = rng.uniform(0.30, 1.00, n)                      # tokens-per-watt gain per vintage
    p['L'] = rng.triangular(3.5, 6.0, 8.0, n)          # economic life of hardware, years
    p['tvfrac'] = rng.uniform(0.30, 0.80, n)
    p['opex'] = rng.uniform(0.25, 0.40, n)
    p['policy'] = rng.random(n) < cfg['p_policy']
    p['policy_cost'] = rng.uniform(0.02, 0.07, n)
    p['wacc'] = rng.uniform(0.08, 0.105, n)
    p['cred'] = rng.random(n) < cfg['p_cred']
    p['cred_add'] = rng.uniform(0.01, 0.03, n)
    p['delta_noise'] = rng.normal(0, 0.04, n)
    p['lam'] = rng.uniform(0.55, 0.75, n); p['cshare'] = rng.uniform(0.5, 0.9, n)
    return p


def set_mode(p, shock=True, policy=True, credit=True, price=True):
    q = dict(p)
    n = len(p['D0'])
    if not shock: q['shock'] = np.zeros(n, bool)
    if not policy: q['policy'] = np.zeros(n, bool)
    if not credit: q['cred'] = np.zeros(n, bool)
    if not price:
        q['defl'] = np.full(n, 0.40); q['eps'] = np.full(n, 1.05)
    return q


def irr_bisect(CF):
    n = CF.shape[0]; t = np.arange(CF.shape[1])
    lo = np.full(n, -0.9); hi = np.full(n, 2.0)
    for _ in range(60):
        mid = (lo + hi) / 2
        v = (CF / (1 + mid)[:, None] ** t).sum(axis=1)
        pos = v > 0
        lo = np.where(pos, mid, lo); hi = np.where(pos, hi, mid)
    return (lo + hi) / 2


PROFILES = {
    'filings6': [1, 1, 1, 1, 1, 1],
    'bcg5': [1, 1, 1, 1, 1],
    'user_3plus3': [1.0, 0.90, 0.80, 0.45, 0.30, 0.20],
    'severe_3plus3': [1.0, 0.80, 0.60, 0.30, 0.20, 0.10],
}


def simulate(p, scale=None, profile=None):
    n = len(p['D0'])
    declared = np.stack([np.full(n, 800.0), p['c27'], p['c28']], axis=1)
    capex = declared * p['alpha'][:, None]                       # AI capex 2026-28, $B
    gw_plan = capex / p['cost_gw'][:, None]
    delta = np.clip(0.25 * p['defl'] + p['delta_noise'], 0.0, 0.25)  # yield decay of installed hardware (H100 rents rose in 2026)

    if profile is not None:
        delta = np.zeros(n)
        p = dict(p); p['L'] = np.full(n, float(len(PROFILES[profile])))
    # ---------------- Q1: build ----------------
    E = np.zeros((n, NY)); cont = np.zeros((n, NY)); backlog = np.zeros(n)
    backlog_end28 = np.zeros(n); avail = np.zeros((n, 6))
    for k in range(6):
        a, c, b = POWER_RANGE[k]
        u = np.clip(p['nu'] + p['nu_noise'][:, k], 0.001, 0.999)
        av = tri_ppf(u, a, c, b)
        if k >= 2:
            av = av * np.where(p['policy'], 1 - p['pol_delay'], 1.0)
        avail[:, k] = av
        plan = gw_plan[:, k] if k < 3 else 0.0
        pending = backlog + plan
        e = np.minimum(pending, av)
        E[:, k] = e
        if k == 2:
            backlog_end28 = pending - e
        backlog = (pending - e) * (1 - p['cancel'])

    # ---------------- demand pool ----------------
    D = np.zeros((n, NY)); D[:, 0] = p['D0']; Dm = p['D0'].copy()
    _fw = 1 + p['w_pass'] * np.maximum(p['k_w'] - 1, 0); _fs = 1 + p['w_pass'] * np.maximum(p['k_s'] - 1, 0)
    _fa = p['w_weak'] * _fw + (1 - p['w_weak']) * _fs
    M_long = p['M'] / (p['tau_s'] * _fa + 1 - p['tau_s'])
    sM = np.clip((M_long - 0.8) / 0.35, 0.2, 1.4)
    for k in range(1, NY):
        yr = T0 + k; kk = k - 1
        B = 1 + (p['B1'] - 1) * p['decay'] ** kk
        B = np.where(p['shock'] & (yr >= p['shock_year']), 1 + (B - 1) * p['shock_mult'], B)
        B = 1 + (B - 1) * sM
        d_t = p['defl'] * 0.85 ** kk
        so_prev = p['so0'] + (p['so_end'] - p['so0']) * min(1.0, (k - 1) / 4.0)
        so_t = p['so0'] + (p['so_end'] - p['so0']) * min(1.0, k / 4.0)
        mix = ((1 - so_t) + so_t * 0.12) / ((1 - so_prev) + so_prev * 0.12)   # open-weight price ~12% of closed (OpenRouter $0.23 vs $1.86)
        rf = B * ((1 - d_t) * mix) ** (1 - p['eps'])
        sat = np.clip(1 - Dm / p['tam'], 0, 1)
        gr = rf - 1; gr = np.where(gr > 0, gr * sat, gr)
        Dm = Dm * (1 + gr); D[:, k] = Dm
    if scale is not None:
        D = D * scale[:, None]

    # ---------------- token subsidy / repricing ----------------
    f_w = 1 + p['w_pass'] * np.maximum(p['k_w'] - 1, 0)
    f_s = 1 + p['w_pass'] * np.maximum(p['k_s'] - 1, 0)
    f_agg = p['w_weak'] * f_w + (1 - p['w_weak']) * f_s          # price multiple customers actually face
    k_cost = p['w_weak'] * p['k_w'] + (1 - p['w_weak']) * p['k_s']  # cost-reflective price multiple
    m_w = 1 - p['k_w'] / f_w                                       # weak lab operating margin after repricing
    sev = np.clip(-m_w / 0.30, 0, 1)                               # weak-lab distress severity
    for k in range(NY):
        yr = T0 + k
        vol = np.where(yr >= p['rep_year'], f_agg ** (-p['eps']), 1.0)
        hair = np.where(yr >= p['rep_year'] + 1, 1 - p['w_weak'] * 0.5 * sev, 1.0)
        D[:, k] = D[:, k] * vol * hair

    # ---------------- Q2: earn ----------------
    Yv = np.zeros((n, 6)); Yv[:, 0] = p['Y']
    for e in range(1, 6):
        d_e = p['defl'] * 0.85 ** (e - 1); eta_e = p['eta'] * 0.85 ** (e - 1)
        Yv[:, e] = Yv[:, e - 1] * (1 + eta_e) * (1 - d_e)
    if scale is not None:
        Yv = Yv * scale[:, None]
    pot_c = np.zeros((n, NY)); pot_o = np.zeros((n, NY)); leg = np.zeros((n, NY))
    util = np.ones((n, NY))
    for t in range(NY):
        leg[:, t] = p['D0'] * (1 - delta) ** t * max(0.0, 1 - max(0, t - 1) / 5.0)
        if 3 <= t <= 5:   # continuation builds only if the market was tight last year
            tight = np.clip((util[:, t - 1] - 0.7) / 0.3, 0, 1)
            cont[:, t] = np.minimum(p['rho'] * tight * gw_plan[:, 2], np.maximum(avail[:, t] - E[:, t], 0))
        for e in range(min(t, 5) + 1):
            age = t - e
            half = 0.5 if age == 0 else 1.0
            if profile is None:
                life_w = np.clip(p['L'] - age, 0, 1)
                base = Yv[:, e] * (1 - delta) ** age * life_w * half
            else:
                pr = PROFILES[profile]
                af = pr[age] if age < len(pr) else 0.0
                base = Yv[:, e] * af * half
            pot_c[:, t] += E[:, e] * base
            pot_o[:, t] += cont[:, e] * base
        S_t = leg[:, t] + pot_c[:, t] + pot_o[:, t]
        util[:, t] = np.minimum(1.0, D[:, t] / np.maximum(S_t, 1e-9))
    S = leg + pot_c + pot_o
    rev_all = np.minimum(D, S)
    rev_c = rev_all * pot_c / np.maximum(S, 1e-9)

    # ---------------- cash flows ----------------
    opex = p['opex'][:, None] + np.where(p['policy'][:, None] & (np.arange(NY) >= 2)[None, :], p['policy_cost'][:, None], 0.0)
    ebitda = rev_c * (1 - opex)
    dep = np.zeros((n, NY))
    for tau in range(3):
        for t in range(tau, NY):
            w = np.clip(p['L'] - (t - tau), 0, 1)
            dep[:, t] += capex[:, tau] * (p['gpu_share'] / p['L'] * w + (1 - p['gpu_share']) / 20.0)
    tax = TAX * np.clip(ebitda - dep, 0, None)
    CF = ebitda - tax
    for tau in range(3):
        CF[:, tau] -= capex[:, tau]
    for e in range(6):
        tend = np.minimum(e + np.rint(p['L']).astype(int), NY - 1)
        np.add.at(CF, (np.arange(n), tend), E[:, e] * p['cost_gw'] * (1 - p['gpu_share']) * p['tvfrac'])
    irr = irr_bisect(CF)
    wacc = p['wacc'] + np.where(p['cred'], p['cred_add'], 0.0)
    cls = np.where(irr < wacc, 'No payback', np.where(irr < 0.15, 'Payback, below forecast', 'Beats forecast'))
    cum = CF.cumsum(axis=1)
    pb = np.where((cum >= 0).any(axis=1), (cum >= 0).argmax(axis=1) + T0, 0)
    # ---------------- Q4: customer value per dollar + J-curve ----------------
    Eus = D / p['phi'][:, None]
    yrs = T0 + np.arange(NY)
    f_t = np.where(yrs[None, :] >= p['rep_year'][:, None], f_agg[:, None], 1.0)
    M_t = p['M'][:, None] * (1 + p['gamma'][:, None]) ** np.arange(NY)[None, :] / (p['tau_s'][:, None] * f_t + 1 - p['tau_s'][:, None])
    V = M_t * Eus
    gdp = GDP26 * (1 + GDP_G) ** np.arange(NY)
    Vus = US_SHARE * V
    gain30 = Vus[:, 4]; net30 = US_SHARE * (M_t[:, 4] - 1) * Eus[:, 4]
    prod_pp = (Vus[:, 4] / gdp[4] - Vus[:, 0] / gdp[0]) * 100 / 4
    net_path = US_SHARE * (M_t - 1) * Eus
    cumnet = net_path.cumsum(axis=1)
    cross = np.where((cumnet >= 0).any(axis=1), (cumnet >= 0).argmax(axis=1) + T0, 0)
    M_cost30 = p['M'] * (1 + p['gamma']) ** 4 / (p['tau_s'] * k_cost + 1 - p['tau_s'])
    labrev30 = D[:, 4] * p['lam'] / p['cshare']
    gw_cum = np.cumsum(E, axis=1)
    # ---------------- Minsky financing states (cohort debt) ----------------
    Kc = capex.sum(axis=1); debt_total = p['fd'] * Kc
    stress = np.zeros((n, NY)); stress[:, 1:4] = np.where(p['cred'], p['cred_add'], 0.0)[:, None]
    r = 0.049 + p['spread0'][:, None] + stress
    interest = np.zeros((n, NY)); principal = np.zeros((n, NY)); bal = np.zeros(n)
    for t in range(NY):
        interest[:, t] = r[:, t] * bal
        if t < 3:
            bal = bal + p['fd'] * capex[:, t]
        else:
            pr = np.minimum(bal, debt_total / 8.0); principal[:, t] = pr; bal = bal - pr
    ebitda_pre = rev_c * (1 - opex)
    win = slice(3, 8)   # 2029-2033
    ponzi = (ebitda_pre[:, win] < interest[:, win]).any(axis=1)
    spec = ((ebitda_pre[:, win] < interest[:, win] + principal[:, win]) & ~(ebitda_pre[:, win] < interest[:, win])).any(axis=1)
    minsky = np.where(ponzi, 'Ponzi', np.where(spec, 'Speculative', 'Hedge'))
    refi_need = np.clip(interest[:, win] + principal[:, win] - ebitda_pre[:, win], 0, None).sum(axis=1)
    # ---------------- two clocks ----------------
    avg_e = (E[:, :6] * (T0 + np.arange(6))[None, :]).sum(axis=1) / np.maximum(E[:, :6].sum(axis=1), 1e-9)
    Tl = avg_e + p['L']
    idx = np.clip(np.floor(Tl - T0).astype(int), 0, NY - 1)
    cum_at = cum[np.arange(n), idx]
    recov = (cum_at + Kc) / Kc
    wins_race = (pb > 0) & (pb <= Tl)
    return dict(E=E, gw_plan=gw_plan, wacc_=wacc, backlog28=backlog_end28, gw28=gw_cum[:, 2], gw30=gw_cum[:, 4], gw_planned=gw_plan.sum(axis=1),
                D=D, rev_c=rev_c, util=util, irr=irr, cls=cls, pb=pb, CF=CF, wacc=wacc,
                gain30=gain30, net30=net30, prod_pp=prod_pp, labrev30=labrev30, capex=capex,
                npv_pi=(CF / (1.095 ** np.arange(NY))).sum(axis=1) / capex.sum(axis=1) + 1.0,
                twh28=gw_cum[:, 2] * 8760 * 0.8 / 1000, avail=avail,
                f_agg=f_agg, k_cost=k_cost, sev=sev, M_t=M_t, M_cost30=M_cost30, cross=cross,
                minsky=minsky, refi_need=refi_need, Tl=Tl, recov=recov, wins_race=wins_race)


def breakeven_scale(p, n_it=14):
    """Per path: common factor on BOTH demand and revenue-per-GW at which cohort IRR == WACC."""
    n = len(p['D0']); lo = np.full(n, 0.2); hi = np.full(n, 12.0)
    for _ in range(n_it):
        mid = np.sqrt(lo * hi)
        o = simulate(p, scale=mid)
        ok = o['irr'] >= o['wacc_']
        hi = np.where(ok, mid, hi); lo = np.where(ok, lo, mid)
    return np.sqrt(lo * hi)


def pct(a, q=(10, 50, 90)):
    return [round(float(np.percentile(a, x)), 3) for x in q]


def shares(cls):
    return {k: round(float(np.mean(cls == k)), 3) for k in ['No payback', 'Payback, below forecast', 'Beats forecast']}


def run(n=60000, seed=42, cfg=None):
    cfg = cfg or default_cfg()
    rng = np.random.default_rng(seed)
    return draw(n, rng, cfg)




# =====================================================================================
# A. Per-GW unit economics under explicit hardware value schedules (deterministic table)
# =====================================================================================
def unit_econ(Y1, profile, C=42.1, chip_share=0.65, wacc=0.095, opex=0.32, tax=0.21, shell_life=15.0, tv_real=0.5):
    pr = np.array(PROFILES[profile], float); L = len(pr)
    rev = Y1 * pr
    ebitda = rev * (1 - opex)
    dep = np.full(L, C * chip_share / L) + C * (1 - chip_share) / shell_life
    taxes = tax * np.clip(ebitda - dep, 0, None)
    cf = ebitda - taxes
    tv = C * (1 - chip_share) * max(0.0, 1 - L / shell_life) * tv_real
    flows = np.concatenate([[-C], cf]); flows[-1] += tv
    t = np.arange(len(flows))
    npv = (flows / (1 + wacc) ** t).sum()
    lo, hi = -0.9, 3.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if (flows / (1 + mid) ** t).sum() > 0: lo = mid
        else: hi = mid
    cum = flows.cumsum()
    pb = int(np.argmax(cum >= 0)) if (cum >= 0).any() else 0
    return dict(rev=rev, ebitda=ebitda, cf=cf, cum=cum, npv=npv, irr=(lo + hi) / 2, payback=pb, tv=tv)


def required_Y1(profile, **kw):
    lo, hi = 1.0, 200.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if unit_econ(mid, profile, **kw)['npv'] > 0: hi = mid
        else: lo = mid
    return (lo + hi) / 2


# =====================================================================================
# C. Anthropic: can revenue carry the compute commitments?  (S-1 / S-1/A figures, see register)
# =====================================================================================
def anthropic_module(n=40000, seed=3, ipo_cash=0.0):
    rng = np.random.default_rng(seed)
    q3 = 16.956                      # Q3-26 revenue $B  (9M 33.242 - H1 16.286)
    g0 = 16.956 / 11.6 - 1           # Q2->Q3 sequential growth 46%
    d = rng.uniform(0.45, 0.92, n)   # [ASSUMPTION] quarterly decay of the growth rate (observed Q1->Q2 144% -> Q2->Q3 46%: ratio 0.32)
    gfl = rng.uniform(0.0, 0.06, n)  # [ASSUMPTION] long-run quarterly growth floor
    NQ = 17                           # Q4-26 .. Q4-30
    rev = np.zeros((n, NQ)); prev = np.full(n, q3)
    for k in range(NQ):
        g = np.maximum(g0 * d ** (k + 1), gfl)
        prev = prev * (1 + g); rev[:, k] = prev
    annual_comp = {2026: 5.2, 2027: 56.8, 2028: 99.6, 2029: 136.1, 2030: 149.9}   # $B; see register (timing of leases is an assumption)
    comp_q = np.zeros(NQ); comp_q[0] = 5.2
    for y, i0 in zip([2027, 2028, 2029, 2030], [1, 5, 9, 13]):
        comp_q[i0:i0 + 4] = annual_comp[y] / 4
    nu_end = rng.uniform(0.28, 0.42, n)   # [ASSUMPTION] non-compute opex / revenue by 2030 (H1-26 actual 49%)
    nu = 0.49 + (nu_end - 0.49)[:, None] * (np.arange(NQ) / (NQ - 1))[None, :]
    cash = np.full(n, 131.7 + ipo_cash); mincash = cash.copy(); first_neg = np.zeros(n)
    for k in range(NQ):
        cash = cash + rev[:, k] * (1 - nu[:, k]) - comp_q[k]
        newneg = (cash < 0) & (first_neg == 0)
        first_neg = np.where(newneg, 2026.75 + 0.25 * (k + 1), first_neg)
        mincash = np.minimum(mincash, cash)
    rev30 = rev[:, 13:17].sum(axis=1); comp30 = annual_comp[2030]
    phi30 = comp30 / rev30
    return dict(rev2027=pct(rev[:, 1:5].sum(axis=1)), rev2028=pct(rev[:, 5:9].sum(axis=1)), rev2029=pct(rev[:, 9:13].sum(axis=1)), rev2030=pct(rev30),
                compute_share_of_revenue_2030=pct(phi30), P_compute_share_le_55pct_2030=round(float(np.mean(phi30 <= 0.55)), 3),
                P_cash_negative_by_2030=round(float(np.mean(mincash < 0)), 3), min_cash_p10_50_90=pct(mincash),
                first_negative_year_p50_among_neg=(round(float(np.median(first_neg[first_neg > 0])), 2) if (first_neg > 0).any() else None),
                revenue_needed_2030_for_55pct_compute_share=round(comp30 / 0.55, 1),
                growth_cagr_needed_from_q3_annualised=round(float(((comp30 / 0.55) / (q3 * 4)) ** (1 / 4.25) - 1), 3))


MEDIANS = dict(alpha=0.70, c27=1150.0, c28=1300.0, cost_gw=45.0, gpu_share=0.525, nu=0.5, cancel=0.10, rho=0.65, pol_delay=0.10,
               D0=150.0, B1=1.90, decay=0.675, defl=0.40, eps=1.05, shock=False, shock_year=2028, shock_mult=0.5, tam=2500.0,
               M=1.15, phi=0.575, Y=14.0, eta=0.65, L=6.0, tvfrac=0.55, opex=0.325, policy=False, policy_cost=0.045,
               wacc=0.0925, cred=False, cred_add=0.02, delta_noise=0.0, lam=0.65, cshare=0.7,
               w_weak=0.45, k_w=1.35, k_s=0.92, w_pass=0.55, rep_year=2028, gamma=0.07, tau_s=0.5, fd=0.45, spread0=0.017,
               so0=0.30, so_end=0.55)


def run_profile(profile, cfg=None, n=40000, seed=42):
    p = run(n=n, seed=seed, cfg=cfg)
    o = simulate(p, profile=profile)
    cum = o['CF'].cumsum(axis=1); K = o['capex'].sum(axis=1)
    return p, o, dict(class_share=shares(o['cls']), irr=pct(o['irr']),
                      recovered_by_2035_pct_of_capex_p10_50_90=[round(float(np.percentile(cum[:, 9] / K * 100 + 100, q)), 1) for q in (10, 50, 90)],
                      never_pays_back_undiscounted=round(float(np.mean(o['pb'] == 0)), 3),
                      infra_rev_2030=pct(o['D'][:, 4]), cohort_rev_2030=pct(o['rev_c'][:, 4]), util_2030_p50=round(float(np.median(o['util'][:, 4])), 2),
                      minsky={k: round(float(np.mean(o['minsky'] == k)), 3) for k in ['Hedge', 'Speculative', 'Ponzi']})


if __name__ == '__main__':
    R = {}
    # A. unit economics
    R['unit_econ_required_Y1'] = {k: round(required_Y1(k), 1) for k in PROFILES}
    R['unit_econ_tables'] = {}
    for prof in ['filings6', 'bcg5', 'user_3plus3']:
        for Y1 in [13.0, 15.0, 20.0]:
            u = unit_econ(Y1, prof)
            R['unit_econ_tables'][f'{prof}@Y1={Y1}'] = dict(rev=[round(x, 1) for x in u['rev']], aftertax_cf=[round(x, 1) for x in u['cf']],
                                                           cum=[round(x, 1) for x in u['cum']], irr=round(u['irr'], 3), payback_year=u['payback'], tv=round(u['tv'], 1))
    # B. Monte Carlo under three hardware regimes (all else equal)
    R['mc_by_hardware_regime'] = {}
    for prof in ['filings6', 'bcg5', 'user_3plus3', 'severe_3plus3']:
        _, _, r = run_profile(prof)
        R['mc_by_hardware_regime'][prof] = r
    # price/volume (Jevons) and open-source stress, under the user's 3+3 schedule
    stress = {}
    for name, cfgu in {'baseline priors': {}, 'open-source squeeze (so_end high, eps low)': 'osq', 'strong Jevons (eps high)': 'jev'}.items():
        cfg = default_cfg()
        p = run(n=40000, seed=9, cfg=cfg)
        if cfgu == 'osq':
            p['so_end'] = np.full(40000, 0.75); p['eps'] = np.full(40000, 0.80); p['defl'] = np.full(40000, 0.55)
        if cfgu == 'jev':
            p['eps'] = np.full(40000, 1.35); p['defl'] = np.full(40000, 0.45)
        o = simulate(p, profile='user_3plus3')
        stress[name] = dict(**shares(o['cls']), infra_rev_2030_p50=round(float(np.median(o['D'][:, 4]))), irr_med=round(float(np.median(o['irr'])), 3))
    R['open_source_and_jevons_under_3plus3'] = stress
    # C. Anthropic
    R['anthropic'] = {'no_IPO_cash': anthropic_module(ipo_cash=0.0), 'with_107bn_IPO_cash (secondary-source figure)': anthropic_module(ipo_cash=107.3)}
    # D. headline MC (filings-based lives) incl. subsidy etc, with revised M
    p = run(n=60000, seed=42); o = simulate(p, profile=None)
    R['headline_default_lives'] = dict(class_share=shares(o['cls']), irr=pct(o['irr']),
        M_today=pct(p['M']), P_M_gt1=round(float(np.mean(p['M'] > 1)), 3), M_2030_realised=pct(o['M_t'][:, 4]),
        productivity_pp=pct(o['prod_pp']), gross_value_US_2030=pct(o['gain30']), net_surplus_2030=pct(o['net30']),
        wins_clock_race=round(float(np.mean(o['wins_race'])), 3), minsky={k: round(float(np.mean(o['minsky'] == k)), 3) for k in ['Hedge', 'Speculative', 'Ponzi']})
    # Jevons calibration from Alphabet (8-K / call): tokens x4 YoY, Cloud revenue x2.03 (includes non-token revenue)
    cal = {}
    for B in [1.2, 1.5, 2.0]:
        for rev_factor in [1.6, 2.03]:
            vol = 4.0; price = rev_factor / vol
            eps = np.log(vol / B) / np.log(1 / price)
            cal[f'organic={B}, revenue_x={rev_factor}'] = round(float(eps), 2)
    R['jevons_calibration_alphabet'] = cal
    with open('payback_v4_results.json', 'w') as f:
        json.dump(R, f, indent=1, default=str)
    print(json.dumps(R, indent=1, default=str))
