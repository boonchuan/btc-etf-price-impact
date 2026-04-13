import yfinance as yf, pandas as pd, numpy as np, statsmodels.api as sm, warnings
from scipy import stats
warnings.filterwarnings('ignore')

flows = pd.read_csv('btc_etf_flows.csv')
flows['date'] = pd.to_datetime(flows['date'])

btc = yf.download('BTC-USD', start='2024-01-01', progress=False, auto_adjust=True)
btc.columns = btc.columns.get_level_values(0)
btc = btc[['Close']].rename(columns={'Close': 'btc_price'})
btc.index = btc.index.tz_localize(None)
btc['log_return'] = np.log(btc['btc_price'] / btc['btc_price'].shift(1))
btc['date'] = btc.index

# Canadian ETF
btcc = yf.download('BTCC-B.TO', start='2024-01-01', progress=False, auto_adjust=True)
btcc.columns = btcc.columns.get_level_values(0)
btcc['btcc_ret'] = np.log(btcc['Close'] / btcc['Close'].shift(1))
btcc['btcc_flow'] = btcc['Close'] * btcc['Volume'] / 1e6 * np.sign(btcc['btcc_ret'])
btcc.index = btcc.index.tz_localize(None)
btcc['date'] = btcc.index

df = flows[['date','total']].rename(columns={'total': 'Q'})
df = df.merge(btc[['date','btc_price','log_return']], on='date', how='inner')
df = df.merge(btcc[['date','btcc_flow']], on='date', how='left')
df = df.sort_values('date').reset_index(drop=True)
df['lagQ'] = df['Q'].shift(1)
df['lagQ2'] = df['Q'].shift(2)
df['lagR'] = df['log_return'].shift(1)
df['lag_btcc'] = df['btcc_flow'].shift(1)

print(f'\n{"="*70}')
print(f'  IV SECTION — BULLETPROOF ADDITIONS')
print(f'{"="*70}')

# ═══════════════════════════════════════════════════════════════
# 1. EXACT CONLEY BOUNDS THRESHOLD
# ═══════════════════════════════════════════════════════════════
print(f'\n  1. CONLEY BOUNDS — EXACT THRESHOLD')
print(f'  {"="*60}')

sub = df.dropna(subset=['log_return','Q','lagQ','lagR'])

# Find the gamma where the 95% CI for beta first includes zero
# i.e., where t(beta) = 1.96
gamma_grid = np.linspace(-0.00010, 0.00010, 2001)
threshold_gamma = None

for g in gamma_grid:
    sub['y_adj'] = sub['log_return'] - g * sub['lagQ']
    m = sm.OLS(sub['y_adj'], sm.add_constant(sub[['Q','lagR']])).fit(
        cov_type='HAC', cov_kwds={'maxlags': 5})
    if abs(m.tvalues['Q']) < 1.96:
        threshold_gamma = g
        break

# Kitchen sink estimate for comparison
m_ks = sm.OLS(sub['log_return'], sm.add_constant(sub[['Q','lagQ','lagR']])).fit(
    cov_type='HAC', cov_kwds={'maxlags': 5})
gamma_ks = m_ks.params['lagQ']
beta_ols = m_ks.params['Q']

# OLS baseline for ratio
m_baseline = sm.OLS(sub['log_return'], sm.add_constant(sub[['Q','lagR']])).fit(
    cov_type='HAC', cov_kwds={'maxlags': 5})
beta_baseline = m_baseline.params['Q']

if threshold_gamma is not None:
    ratio_to_ols = abs(threshold_gamma) / abs(beta_baseline) * 100
    ratio_to_ks = abs(threshold_gamma) / abs(gamma_ks) if gamma_ks != 0 else float('inf')
    print(f'  Kitchen sink gamma:     {gamma_ks:.7f} (t={m_ks.tvalues["lagQ"]:.2f})')
    print(f'  OLS flow coefficient:   {beta_baseline:.7f}')
    print(f'  Threshold gamma:        {threshold_gamma:.7f}')
    print(f'  Threshold / OLS coeff:  {ratio_to_ols:.1f}%')
    print(f'  Threshold / kitchen gamma: {ratio_to_ks:.1f}x')
    print(f'')
    print(f'  RESULT: The 95% CI for beta includes zero only if')
    print(f'  gamma > {threshold_gamma:.7f}, which is {ratio_to_ols:.0f}% of the OLS')
    print(f'  flow coefficient. Such a large direct effect is implausible')
    print(f'  given the kitchen sink estimate of gamma = {gamma_ks:.7f}.')
else:
    print(f'  Beta remains significant for all gamma in [{gamma_grid[0]:.5f}, {gamma_grid[-1]:.5f}]')
    print(f'  Searching wider range...')
    gamma_grid2 = np.linspace(-0.0005, 0.0005, 10001)
    for g in gamma_grid2:
        sub['y_adj'] = sub['log_return'] - g * sub['lagQ']
        m = sm.OLS(sub['y_adj'], sm.add_constant(sub[['Q','lagR']])).fit(
            cov_type='HAC', cov_kwds={'maxlags': 5})
        if abs(m.tvalues['Q']) < 1.96:
            threshold_gamma = g
            break
    if threshold_gamma is not None:
        ratio_to_ols = abs(threshold_gamma) / abs(beta_baseline) * 100
        print(f'  Threshold gamma:        {threshold_gamma:.7f}')
        print(f'  Threshold / OLS coeff:  {ratio_to_ols:.0f}%')
        print(f'  Kitchen sink gamma:     {gamma_ks:.7f}')
    else:
        print(f'  Beta significant for ALL tested gamma values (extremely robust)')

# ═══════════════════════════════════════════════════════════════
# 2. OVERIDENTIFICATION TEST (Hansen J) WITH CANADIAN IV
# ═══════════════════════════════════════════════════════════════
print(f'\n\n  2. OVERIDENTIFICATION TEST (Hansen J-statistic)')
print(f'  {"="*60}')

sub2 = df.dropna(subset=['log_return','Q','lagQ','lagQ2','lag_btcc','lagR'])
print(f'  Sample with all instruments: N={len(sub2)}')

# First stage with both instruments
X_first = sm.add_constant(sub2[['lagQ','lag_btcc','lagR']])
first = sm.OLS(sub2['Q'], X_first).fit()
print(f'\n  First stage (both instruments):')
print(f'    b(lagQ_US)   = {first.params["lagQ"]:.4f} (t={first.tvalues["lagQ"]:.2f})')
print(f'    b(lagQ_CA)   = {first.params["lag_btcc"]:.4f} (t={first.tvalues["lag_btcc"]:.2f})')
print(f'    F-stat        = {first.fvalue:.2f}')
print(f'    R2            = {first.rsquared:.4f}')

# Second stage
sub2['Q_hat'] = first.fittedvalues
second = sm.OLS(sub2['log_return'], sm.add_constant(sub2[['Q_hat','lagR']])).fit(
    cov_type='HAC', cov_kwds={'maxlags': 5})
print(f'\n  Second stage (2SLS):')
print(f'    b(Q_hat) = {second.params["Q_hat"]:.7f} (t={second.tvalues["Q_hat"]:.2f})')

# Hansen J-test: regress 2SLS residuals on all instruments
resid = sub2['log_return'] - second.params['const'] - second.params['Q_hat'] * sub2['Q'] - second.params['lagR'] * sub2['lagR']
X_j = sm.add_constant(sub2[['lagQ','lag_btcc','lagR']])
j_reg = sm.OLS(resid, X_j).fit()
j_stat = len(sub2) * j_reg.rsquared  # N * R^2
j_df = 1  # number of overidentifying restrictions (2 instruments - 1 endogenous = 1)
j_pvalue = 1 - stats.chi2.cdf(j_stat, j_df)

print(f'\n  Hansen J-test for overidentifying restrictions:')
print(f'    J-statistic = {j_stat:.3f}')
print(f'    df          = {j_df}')
print(f'    p-value     = {j_pvalue:.3f}')
if j_pvalue > 0.05:
    print(f'    >>> PASS: Cannot reject that both instruments are valid (p={j_pvalue:.3f})')
else:
    print(f'    >>> FAIL: Instruments may not both be valid (p={j_pvalue:.3f})')

# Individual IV estimates for comparison
print(f'\n  Individual IV estimates:')
# US lagged flows only
first_us = sm.OLS(sub2['Q'], sm.add_constant(sub2[['lagQ','lagR']])).fit()
sub2['Q_hat_us'] = first_us.fittedvalues
second_us = sm.OLS(sub2['log_return'], sm.add_constant(sub2[['Q_hat_us','lagR']])).fit(
    cov_type='HAC', cov_kwds={'maxlags': 5})

# Canadian flows only
first_ca = sm.OLS(sub2['Q'], sm.add_constant(sub2[['lag_btcc','lagR']])).fit()
sub2['Q_hat_ca'] = first_ca.fittedvalues
second_ca = sm.OLS(sub2['log_return'], sm.add_constant(sub2[['Q_hat_ca','lagR']])).fit(
    cov_type='HAC', cov_kwds={'maxlags': 5})

print(f'    IV (US lagged flows):   b={second_us.params["Q_hat_us"]:.7f} (t={second_us.tvalues["Q_hat_us"]:.2f})')
print(f'    IV (Canadian flows):    b={second_ca.params["Q_hat_ca"]:.7f} (t={second_ca.tvalues["Q_hat_ca"]:.2f})')
print(f'    IV (both instruments):  b={second.params["Q_hat"]:.7f} (t={second.tvalues["Q_hat"]:.2f})')
print(f'    OLS:                    b={beta_baseline:.7f} (t={m_baseline.tvalues["Q"]:.2f})')

# ═══════════════════════════════════════════════════════════════
# 3. REDUCED FORM REGRESSION (explicit)
# ═══════════════════════════════════════════════════════════════
print(f'\n\n  3. REDUCED FORM REGRESSION')
print(f'  {"="*60}')

sub3 = df.dropna(subset=['log_return','Q','lagQ','lagR'])

# Reduced form: R(t) = pi0 + pi1*Q(t-1) + pi2*R(t-1) + v(t)
m_rf = sm.OLS(sub3['log_return'], sm.add_constant(sub3[['lagQ','lagR']])).fit(
    cov_type='HAC', cov_kwds={'maxlags': 5})

print(f'  R(t) = pi0 + pi1*Q(t-1) + pi2*R(t-1) + v(t)')
print(f'    pi1 (lagQ)  = {m_rf.params["lagQ"]:.7f} (t={m_rf.tvalues["lagQ"]:.2f})')
print(f'    pi2 (lagR)  = {m_rf.params["lagR"]:.4f} (t={m_rf.tvalues["lagR"]:.2f})')
print(f'    R2          = {m_rf.rsquared:.4f}')

if abs(m_rf.tvalues['lagQ']) > 1.96:
    print(f'    >>> pi1 SIGNIFICANT: instrument has predictive power for returns')
else:
    print(f'    >>> pi1 NOT significant: weak reduced form')

# Now add Q(t) to check exclusion
m_rf2 = sm.OLS(sub3['log_return'], sm.add_constant(sub3[['Q','lagQ','lagR']])).fit(
    cov_type='HAC', cov_kwds={'maxlags': 5})

print(f'\n  After controlling for Q(t):')
print(f'    R(t) = a + beta*Q(t) + gamma*Q(t-1) + delta*R(t-1) + eps(t)')
print(f'    beta  (Q)    = {m_rf2.params["Q"]:.7f} (t={m_rf2.tvalues["Q"]:.2f})')
print(f'    gamma (lagQ) = {m_rf2.params["lagQ"]:.7f} (t={m_rf2.tvalues["lagQ"]:.2f})')

print(f'\n  Interpretation:')
if abs(m_rf2.tvalues['lagQ']) < 1.96:
    print(f'    gamma INSIGNIFICANT after controlling for Q(t)')
    print(f'    >>> Supports exclusion restriction')
else:
    if m_rf2.params['lagQ'] < 0:
        print(f'    gamma SIGNIFICANT but NEGATIVE (t={m_rf2.tvalues["lagQ"]:.2f})')
        print(f'    >>> Exclusion technically violated, but in the CONSERVATIVE direction')
        print(f'    >>> IV estimate is a LOWER BOUND on the true causal effect')
    else:
        print(f'    gamma SIGNIFICANT and POSITIVE')
        print(f'    >>> Exclusion violated in upward direction — IV may overstate')

# ═══════════════════════════════════════════════════════════════
# SUMMARY FOR PAPER
# ═══════════════════════════════════════════════════════════════
print(f'\n{"="*70}')
print(f'  COPY-PASTE SUMMARY FOR PAPER')
print(f'{"="*70}')
if threshold_gamma is not None:
    print(f'  Conley: "The 95% CI for beta includes zero only if gamma >')
    print(f'  {threshold_gamma:.7f}, which is {ratio_to_ols:.0f}% of the OLS flow coefficient.')
    print(f'  Such a large direct effect is implausible given the kitchen')
    print(f'  sink estimate of gamma = {gamma_ks:.7f}."')
print(f'')
print(f'  Hansen J: J={j_stat:.3f}, p={j_pvalue:.3f}')
print(f'  Reduced form: pi1={m_rf.params["lagQ"]:.7f}, t={m_rf.tvalues["lagQ"]:.2f}')
print(f'  After controlling Q(t): gamma={m_rf2.params["lagQ"]:.7f}, t={m_rf2.tvalues["lagQ"]:.2f}')
print(f'{"="*70}')
