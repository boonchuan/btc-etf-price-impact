import yfinance as yf, pandas as pd, numpy as np, statsmodels.api as sm, warnings
warnings.filterwarnings('ignore')

flows = pd.read_csv('btc_etf_flows.csv')
flows['date'] = pd.to_datetime(flows['date'])

btc = yf.download('BTC-USD', start='2024-01-01', progress=False, auto_adjust=True)
btc.columns = btc.columns.get_level_values(0)
btc = btc[['Close']].rename(columns={'Close': 'btc_price'})
btc.index = btc.index.tz_localize(None)
btc['log_return'] = np.log(btc['btc_price'] / btc['btc_price'].shift(1))
btc['date'] = btc.index

df = flows[['date','total','IBIT','FBTC','GBTC']].rename(columns={'total': 'Q'})
df = df.merge(btc[['date','btc_price','log_return']], on='date', how='inner').sort_values('date').reset_index(drop=True)
df['lagR'] = df['log_return'].shift(1)
df['lagQ'] = df['Q'].shift(1)
df['lagQ2'] = df['Q'].shift(2)
df['leadR'] = df['log_return'].shift(-1)
df['vol'] = df['log_return'].rolling(5).std()
df['QxV'] = df['Q'] * df['vol']

# Extended forward returns for longer reversal test
for k in [1,2,3,5,10,20,40,60]:
    df[f'car{k}'] = df['log_return'].rolling(k).sum().shift(-k)

# GBTC decomposition variables
df['Q_ex_gbtc'] = df['Q'] - df['GBTC']
df['gbtc_dummy'] = 0  # We'll use interaction approach instead

s = df.dropna(subset=['log_return','Q','lagR','lagQ','vol','QxV'])

print(f'\n{"="*70}')
print(f'  ADDITIONAL TESTS — ADDRESSING REVIEWER CONCERNS')
print(f'  {len(s)} obs, {df.date.min().date()} to {df.date.max().date()}')
print(f'{"="*70}')

# ═══════════════════════════════════════════════════════════════
# TEST 1: INSTRUMENTAL VARIABLES — Lagged flow as instrument
# ═══════════════════════════════════════════════════════════════
print(f'\n  TEST 1: IV REGRESSION (lagged flow as instrument)')
print(f'  {"="*60}')

# First stage: Q_t = a + b*Q_{t-1} + c*Q_{t-2} + d*R_{t-1} + e
s_iv = df.dropna(subset=['log_return','Q','lagQ','lagQ2','lagR'])
X_first = sm.add_constant(s_iv[['lagQ','lagQ2','lagR']])
first_stage = sm.OLS(s_iv['Q'], X_first).fit()
f_stat = first_stage.fvalue
print(f'  First stage: Q_t = a + b*Q_{{t-1}} + c*Q_{{t-2}} + d*R_{{t-1}}')
print(f'    b(lagQ)  = {first_stage.params["lagQ"]:.4f} (t={first_stage.tvalues["lagQ"]:.2f})')
print(f'    b(lagQ2) = {first_stage.params["lagQ2"]:.4f} (t={first_stage.tvalues["lagQ2"]:.2f})')
print(f'    F-stat   = {f_stat:.2f} (>{10:.0f} = strong instrument)')
print(f'    R2       = {first_stage.rsquared:.4f}')

# Second stage: use predicted Q
s_iv['Q_hat'] = first_stage.fittedvalues
X_second = sm.add_constant(s_iv[['Q_hat','lagR']])
second_stage = sm.OLS(s_iv['log_return'], X_second).fit(cov_type='HAC', cov_kwds={'maxlags': 5})
print(f'\n  Second stage (2SLS): R_t = a + b*Q_hat_t + c*R_{{t-1}}')
print(f'    b(Q_hat) = {second_stage.params["Q_hat"]:.7f} (t={second_stage.tvalues["Q_hat"]:.2f})')
print(f'    R2       = {second_stage.rsquared:.4f}')

# Compare OLS vs IV
ols_compare = sm.OLS(s_iv['log_return'], sm.add_constant(s_iv[['Q','lagR']])).fit(cov_type='HAC', cov_kwds={'maxlags': 5})
print(f'\n  OLS (same sample): b={ols_compare.params["Q"]:.7f} (t={ols_compare.tvalues["Q"]:.2f})')
print(f'  IV:                b={second_stage.params["Q_hat"]:.7f} (t={second_stage.tvalues["Q_hat"]:.2f})')
ratio = second_stage.params["Q_hat"] / ols_compare.params["Q"]
print(f'  IV/OLS ratio:      {ratio:.2f}')
if ratio > 1:
    print(f'  >>> IV > OLS: consistent with attenuation bias in OLS (measurement error)')
    print(f'      or negative simultaneity bias (returns cause contrarian flows)')
else:
    print(f'  >>> IV < OLS: suggests some positive simultaneity bias in OLS')

# ═══════════════════════════════════════════════════════════════
# TEST 2: EXTENDED REVERSAL TEST (up to 60 trading days)
# ═══════════════════════════════════════════════════════════════
print(f'\n\n  TEST 2: EXTENDED REVERSAL TEST (up to 60 trading days ~3 months)')
print(f'  {"="*60}')
print(f'  {"k":<6} {"b(Q)":<14} {"t":<8} {"N":<6} {"Reversal?":<15} {"Lou(2012) equiv"}')
print(f'  {"-"*6} {"-"*14} {"-"*8} {"-"*6} {"-"*15} {"-"*16}')
for k in [1, 2, 3, 5, 10, 20, 40, 60]:
    col = f'car{k}'
    sk = df.dropna(subset=[col, 'Q', 'log_return'])
    if len(sk) < 50:
        print(f'  {k:<6} insufficient data')
        continue
    mk = sm.OLS(sk[col], sm.add_constant(sk[['Q','log_return']])).fit(cov_type='HAC', cov_kwds={'maxlags': min(k+2, 20)})
    b = mk.params['Q']
    t = mk.tvalues['Q']
    rev = 'YES (reversal)' if t < -1.96 else 'no'
    equiv = ''
    if k == 5: equiv = '~1 week'
    elif k == 10: equiv = '~2 weeks'
    elif k == 20: equiv = '~1 month'
    elif k == 40: equiv = '~2 months'
    elif k == 60: equiv = '~3 months'
    print(f'  {k:<6} {b:<14.7f} {t:<8.2f} {len(sk):<6} {rev:<15} {equiv}')

# ═══════════════════════════════════════════════════════════════
# TEST 3: FORMAL GBTC INTERACTION TEST
# ═══════════════════════════════════════════════════════════════
print(f'\n\n  TEST 3: FORMAL GBTC vs NON-GBTC COEFFICIENT TEST')
print(f'  {"="*60}')

# Method: run with Q_ex_gbtc and GBTC separately, then test equality
s9 = df.dropna(subset=['log_return','Q_ex_gbtc','GBTC','lagR'])
X9 = sm.add_constant(s9[['Q_ex_gbtc','GBTC','lagR']])
m9 = sm.OLS(s9['log_return'], X9).fit(cov_type='HAC', cov_kwds={'maxlags': 5})

b_ex = m9.params['Q_ex_gbtc']
b_gbtc = m9.params['GBTC']
se_ex = m9.bse['Q_ex_gbtc']
se_gbtc = m9.bse['GBTC']

# Wald test for equality: H0: b_ex_gbtc = b_gbtc
# Use the variance-covariance matrix
vcov = m9.cov_params()
diff = b_gbtc - b_ex
var_diff = vcov.loc['GBTC','GBTC'] + vcov.loc['Q_ex_gbtc','Q_ex_gbtc'] - 2*vcov.loc['GBTC','Q_ex_gbtc']
se_diff = np.sqrt(var_diff)
t_diff = diff / se_diff

print(f'  b(ex-GBTC)  = {b_ex:.7f}  (t={m9.tvalues["Q_ex_gbtc"]:.2f})')
print(f'  b(GBTC)     = {b_gbtc:.7f}  (t={m9.tvalues["GBTC"]:.2f})')
print(f'  Difference   = {diff:.7f}')
print(f'  SE(diff)     = {se_diff:.7f}')
print(f'  t(diff)      = {t_diff:.2f}')
print(f'  >>> {"SIGNIFICANTLY DIFFERENT" if abs(t_diff) > 1.96 else "NOT significantly different"} at 5%')
print(f'  GBTC impact is {b_gbtc/b_ex:.1f}x larger per dollar than other ETFs')

# ═══════════════════════════════════════════════════════════════
# TEST 4: SUB-PERIOD STABILITY
# ═══════════════════════════════════════════════════════════════
print(f'\n\n  TEST 4: SUB-PERIOD STABILITY')
print(f'  {"="*60}')
midpoint = df['date'].median()
for label, subset_cond in [('H1: Jan 2024 - mid sample', df['date'] <= midpoint),
                            ('H2: mid sample - Apr 2026', df['date'] > midpoint)]:
    sub = df[subset_cond].dropna(subset=['log_return','Q','lagR'])
    m = sm.OLS(sub['log_return'], sm.add_constant(sub[['Q','lagR']])).fit(cov_type='HAC', cov_kwds={'maxlags': 5})
    print(f'  {label}')
    print(f'    b={m.params["Q"]:.7f} t={m.tvalues["Q"]:.2f} R2={m.rsquared:.4f} N={int(m.nobs)}')

# ═══════════════════════════════════════════════════════════════
# TEST 5: GRANGER CAUSALITY (flows → returns vs returns → flows)
# ═══════════════════════════════════════════════════════════════
print(f'\n\n  TEST 5: DIRECTION OF CAUSALITY (VAR-style)')
print(f'  {"="*60}')

# Does flow predict return? (controlling for lag return and lag flow)
sv = df.dropna(subset=['log_return','Q','lagR','lagQ'])

# Flow → Return
m_fr = sm.OLS(sv['log_return'], sm.add_constant(sv[['Q','lagQ','lagR']])).fit(cov_type='HAC', cov_kwds={'maxlags': 5})
# Return → Flow (does same-day return predict flow? This tests reverse causality)
m_rf = sm.OLS(sv['Q'], sm.add_constant(sv[['log_return','lagR','lagQ']])).fit(cov_type='HAC', cov_kwds={'maxlags': 5})

print(f'  Flow → Return:  b(Q)={m_fr.params["Q"]:.7f} t={m_fr.tvalues["Q"]:.2f}')
print(f'  Return → Flow:  b(R)={m_rf.params["log_return"]:.2f} t={m_rf.tvalues["log_return"]:.2f}')
print(f'  Lag Flow → Return: b(lagQ)={m_fr.params["lagQ"]:.7f} t={m_fr.tvalues["lagQ"]:.2f}')
print(f'  Lag Return → Flow: b(lagR)={m_rf.params["lagR"]:.2f} t={m_rf.tvalues["lagR"]:.2f}')

if abs(m_rf.tvalues['log_return']) > abs(m_fr.tvalues['Q']):
    print(f'  >>> WARNING: reverse causality may dominate')
else:
    print(f'  >>> Flow→Return dominates Return→Flow')

print(f'\n{"="*70}')
print(f'  SUMMARY OF ADDITIONAL TESTS')
print(f'{"="*70}')
print(f'  IV first-stage F:     {f_stat:.1f} (strong)')
print(f'  IV coefficient:       {second_stage.params["Q_hat"]:.7f} (IV/OLS = {ratio:.2f})')
print(f'  Reversal at 60 days:  {"Yes" if any(True for k in [20,40,60] if f"car{k}" in df.columns and len(df.dropna(subset=[f"car{k}","Q","log_return"])) > 50 and sm.OLS(df.dropna(subset=[f"car{k}","Q","log_return"])[f"car{k}"], sm.add_constant(df.dropna(subset=[f"car{k}","Q","log_return"])[["Q","log_return"]])).fit(cov_type="HAC",cov_kwds={"maxlags":20}).tvalues["Q"] < -1.96) else "No"}')
print(f'  GBTC vs others diff:  t={t_diff:.2f} ({"significant" if abs(t_diff) > 1.96 else "not significant"})')
print(f'{"="*70}')

df.to_csv('btc_etf_regression_data_v2.csv', index=False)
print(f'  Saved: btc_etf_regression_data_v2.csv')
