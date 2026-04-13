import yfinance as yf, pandas as pd, numpy as np, statsmodels.api as sm, warnings
from scipy import stats
warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════
# LOAD BASE DATA
# ═══════════════════════════════════════════════════════════════
flows = pd.read_csv('btc_etf_flows.csv')
flows['date'] = pd.to_datetime(flows['date'])

btc = yf.download('BTC-USD', start='2024-01-01', progress=False, auto_adjust=True)
btc.columns = btc.columns.get_level_values(0)
btc = btc[['Close']].rename(columns={'Close': 'btc_price'})
btc.index = btc.index.tz_localize(None)
btc['log_return'] = np.log(btc['btc_price'] / btc['btc_price'].shift(1))
btc['date'] = btc.index

# ═══════════════════════════════════════════════════════════════
# DOWNLOAD INSTRUMENT DATA
# ═══════════════════════════════════════════════════════════════
print('Downloading macro instruments...')

instruments = {}
tickers = {
    'JPY=X':    'USD/JPY',
    'DX-Y.NYB': 'DXY (Dollar Index)',
    '^TNX':     'US 10Y yield',
    'BTCC-B.TO':'Canadian BTC ETF',
}

for ticker, name in tickers.items():
    try:
        d = yf.download(ticker, start='2023-12-01', progress=False, auto_adjust=True)
        d.columns = d.columns.get_level_values(0)
        d.index = d.index.tz_localize(None)
        d['date'] = d.index
        instruments[ticker] = d
        print(f'  {name} ({ticker}): {len(d)} days')
    except Exception as e:
        print(f'  {name} ({ticker}): FAILED - {e}')

# ═══════════════════════════════════════════════════════════════
# CONSTRUCT INSTRUMENTS
# ═══════════════════════════════════════════════════════════════
print('\nConstructing instruments...')

df = flows[['date', 'total']].rename(columns={'total': 'Q'})
df = df.merge(btc[['date', 'btc_price', 'log_return']], on='date', how='inner')

# 1. JPY CARRY TRADE INSTRUMENT
# Carry trade unwind = JPY strengthening (USD/JPY falling)
# Instrument: negative change in USD/JPY (yen appreciation = outflow pressure)
if 'JPY=X' in instruments:
    jpy = instruments['JPY=X'][['date', 'Close']].rename(columns={'Close': 'usdjpy'})
    jpy['d_usdjpy'] = jpy['usdjpy'].pct_change()  # positive = yen weakening
    jpy['usdjpy_vol'] = jpy['d_usdjpy'].rolling(5).std()
    # Carry unwind signal: large yen appreciation (negative d_usdjpy)
    jpy['carry_unwind'] = -jpy['d_usdjpy']  # positive = yen strengthening = unwind
    # Interaction: magnitude of move × volatility regime
    jpy['carry_instrument'] = jpy['carry_unwind'] * jpy['usdjpy_vol']
    df = df.merge(jpy[['date', 'd_usdjpy', 'usdjpy_vol', 'carry_unwind', 'carry_instrument']],
                  on='date', how='left')
    print(f'  JPY carry instrument: {df["carry_unwind"].notna().sum()} obs')

# 2. DXY INSTRUMENT
# Dollar strengthening → ETF outflows (higher hedging costs, risk-off)
if 'DX-Y.NYB' in instruments:
    dxy = instruments['DX-Y.NYB'][['date', 'Close']].rename(columns={'Close': 'dxy'})
    dxy['d_dxy'] = dxy['dxy'].pct_change()  # positive = dollar strengthening
    dxy['dxy_surprise'] = dxy['d_dxy'] - dxy['d_dxy'].rolling(20).mean()  # deviation from trend
    df = df.merge(dxy[['date', 'd_dxy', 'dxy_surprise']], on='date', how='left')
    print(f'  DXY instrument: {df["d_dxy"].notna().sum()} obs')

# 3. US 10Y YIELD (control for US rate environment)
if '^TNX' in instruments:
    tnx = instruments['^TNX'][['date', 'Close']].rename(columns={'Close': 'us10y'})
    tnx['d_us10y'] = tnx['us10y'].diff()
    df = df.merge(tnx[['date', 'd_us10y']], on='date', how='left')

# 4. CANADIAN ETF (keep for overidentification)
if 'BTCC-B.TO' in instruments:
    btcc = instruments['BTCC-B.TO']
    btcc['btcc_ret'] = np.log(btcc['Close'] / btcc['Close'].shift(1))
    btcc['btcc_flow'] = btcc['Close'] * btcc['Volume'] / 1e6 * np.sign(btcc['btcc_ret'])
    df = df.merge(btcc[['date', 'btcc_flow']], on='date', how='left')

# Lagged instruments (for IV: use yesterday's macro shock to predict today's flow)
df = df.sort_values('date').reset_index(drop=True)
df['lagR'] = df['log_return'].shift(1)
df['lagQ'] = df['Q'].shift(1)

for col in ['carry_unwind', 'carry_instrument', 'd_dxy', 'dxy_surprise', 'd_usdjpy',
            'd_us10y', 'btcc_flow']:
    if col in df.columns:
        df[f'lag_{col}'] = df[col].shift(1)

print(f'\nMerged dataset: {len(df)} obs')

# ═══════════════════════════════════════════════════════════════
# IV REGRESSIONS
# ═══════════════════════════════════════════════════════════════
print(f'\n{"="*70}')
print(f'  JGB CARRY TRADE & DXY INSTRUMENTS')
print(f'{"="*70}')

# Check which instruments we have
has_jpy = 'lag_carry_unwind' in df.columns
has_dxy = 'lag_d_dxy' in df.columns
has_btcc = 'lag_btcc_flow' in df.columns

# ─── A. JPY CARRY TRADE AS SOLE INSTRUMENT ───
if has_jpy:
    print(f'\n  A. JPY CARRY TRADE INSTRUMENT')
    print(f'  {"="*60}')
    
    sub = df.dropna(subset=['log_return', 'Q', 'lag_carry_unwind', 'lagR'])
    print(f'  N = {len(sub)}')
    
    # First stage: Q(t) = a + b*carry_unwind(t-1) + c*R(t-1)
    X1 = sm.add_constant(sub[['lag_carry_unwind', 'lagR']])
    first_jpy = sm.OLS(sub['Q'], X1).fit()
    print(f'\n  First stage: Q(t) = a + b*CarryUnwind(t-1) + c*R(t-1)')
    print(f'    b(carry)  = {first_jpy.params["lag_carry_unwind"]:.2f} (t={first_jpy.tvalues["lag_carry_unwind"]:.2f})')
    print(f'    F-stat    = {first_jpy.fvalue:.2f} {"(strong)" if first_jpy.fvalue > 10 else "(WEAK)"}')
    print(f'    R2        = {first_jpy.rsquared:.4f}')
    
    if first_jpy.fvalue > 5:
        sub['Q_hat_jpy'] = first_jpy.fittedvalues
        second_jpy = sm.OLS(sub['log_return'], sm.add_constant(sub[['Q_hat_jpy', 'lagR']])).fit(
            cov_type='HAC', cov_kwds={'maxlags': 5})
        print(f'\n  Second stage:')
        print(f'    b(Q_hat)  = {second_jpy.params["Q_hat_jpy"]:.7f} (t={second_jpy.tvalues["Q_hat_jpy"]:.2f})')
    else:
        print(f'  WEAK first stage — cannot use as instrument')

# ─── B. DXY AS SOLE INSTRUMENT ───
if has_dxy:
    print(f'\n\n  B. DXY (DOLLAR INDEX) INSTRUMENT')
    print(f'  {"="*60}')
    
    sub = df.dropna(subset=['log_return', 'Q', 'lag_d_dxy', 'lagR'])
    print(f'  N = {len(sub)}')
    
    X1 = sm.add_constant(sub[['lag_d_dxy', 'lagR']])
    first_dxy = sm.OLS(sub['Q'], X1).fit()
    print(f'\n  First stage: Q(t) = a + b*DXY_change(t-1) + c*R(t-1)')
    print(f'    b(DXY)    = {first_dxy.params["lag_d_dxy"]:.2f} (t={first_dxy.tvalues["lag_d_dxy"]:.2f})')
    print(f'    F-stat    = {first_dxy.fvalue:.2f} {"(strong)" if first_dxy.fvalue > 10 else "(WEAK)"}')
    print(f'    R2        = {first_dxy.rsquared:.4f}')
    
    if first_dxy.fvalue > 5:
        sub['Q_hat_dxy'] = first_dxy.fittedvalues
        second_dxy = sm.OLS(sub['log_return'], sm.add_constant(sub[['Q_hat_dxy', 'lagR']])).fit(
            cov_type='HAC', cov_kwds={'maxlags': 5})
        print(f'\n  Second stage:')
        print(f'    b(Q_hat)  = {second_dxy.params["Q_hat_dxy"]:.7f} (t={second_dxy.tvalues["Q_hat_dxy"]:.2f})')
    else:
        print(f'  WEAK first stage — cannot use as instrument')

# ─── C. COMBINED: JPY + DXY + CANADIAN (OVERIDENTIFIED) ───
print(f'\n\n  C. COMBINED INSTRUMENT SET (JPY + DXY + Canadian)')
print(f'  {"="*60}')

iv_cols = []
iv_names = []
if has_jpy:
    iv_cols.append('lag_carry_unwind'); iv_names.append('JPY carry')
if has_dxy:
    iv_cols.append('lag_d_dxy'); iv_names.append('DXY change')
if has_btcc:
    iv_cols.append('lag_btcc_flow'); iv_names.append('Canadian flow')

# Also add lagged US flow for comparison
iv_cols_full = iv_cols + ['lagQ']
iv_names_full = iv_names + ['Lagged US flow']

sub = df.dropna(subset=['log_return', 'Q', 'lagR'] + iv_cols_full)
print(f'  N = {len(sub)}')
print(f'  Instruments: {", ".join(iv_names_full)}')

# First stage with all instruments
X_first = sm.add_constant(sub[iv_cols_full + ['lagR']])
first_all = sm.OLS(sub['Q'], X_first).fit()
print(f'\n  First stage (all instruments):')
for col, name in zip(iv_cols_full, iv_names_full):
    print(f'    {name:<20} b={first_all.params[col]:>12.4f} (t={first_all.tvalues[col]:.2f})')
print(f'    F-stat = {first_all.fvalue:.2f}')
print(f'    R2     = {first_all.rsquared:.4f}')

# Second stage
sub['Q_hat_all'] = first_all.fittedvalues
second_all = sm.OLS(sub['log_return'], sm.add_constant(sub[['Q_hat_all', 'lagR']])).fit(
    cov_type='HAC', cov_kwds={'maxlags': 5})
print(f'\n  Second stage (2SLS):')
print(f'    b(Q_hat) = {second_all.params["Q_hat_all"]:.7f} (t={second_all.tvalues["Q_hat_all"]:.2f})')

# Hansen J-test (overidentification)
n_instruments = len(iv_cols_full)
n_endogenous = 1
overid_df = n_instruments - n_endogenous

resid = sub['log_return'] - second_all.params['const'] - second_all.params['Q_hat_all'] * sub['Q'] - second_all.params['lagR'] * sub['lagR']
X_j = sm.add_constant(sub[iv_cols_full + ['lagR']])
j_reg = sm.OLS(resid, X_j).fit()
j_stat = len(sub) * j_reg.rsquared
j_pvalue = 1 - stats.chi2.cdf(j_stat, overid_df)

print(f'\n  Hansen J-test:')
print(f'    J-statistic = {j_stat:.3f}')
print(f'    df          = {overid_df}')
print(f'    p-value     = {j_pvalue:.3f}')
print(f'    >>> {"PASS" if j_pvalue > 0.05 else "FAIL"}: {"Cannot reject" if j_pvalue > 0.05 else "Reject"} instrument validity')

# ─── D. MACRO-ONLY INSTRUMENTS (excluding lagged US flows) ───
if len(iv_cols) >= 1:
    print(f'\n\n  D. MACRO-ONLY INSTRUMENTS (no lagged US flows)')
    print(f'  {"="*60}')
    print(f'  This addresses the concern that lagged flows violate exclusion.')
    
    sub2 = df.dropna(subset=['log_return', 'Q', 'lagR'] + iv_cols)
    print(f'  N = {len(sub2)}')
    print(f'  Instruments: {", ".join(iv_names)} (macro only)')
    
    X_macro = sm.add_constant(sub2[iv_cols + ['lagR']])
    first_macro = sm.OLS(sub2['Q'], X_macro).fit()
    print(f'\n  First stage:')
    for col, name in zip(iv_cols, iv_names):
        print(f'    {name:<20} b={first_macro.params[col]:>12.4f} (t={first_macro.tvalues[col]:.2f})')
    print(f'    F-stat = {first_macro.fvalue:.2f} {"(strong)" if first_macro.fvalue > 10 else "(WEAK)"}')
    
    if first_macro.fvalue > 5:
        sub2['Q_hat_macro'] = first_macro.fittedvalues
        second_macro = sm.OLS(sub2['log_return'], sm.add_constant(sub2[['Q_hat_macro', 'lagR']])).fit(
            cov_type='HAC', cov_kwds={'maxlags': 5})
        print(f'\n  Second stage:')
        print(f'    b(Q_hat) = {second_macro.params["Q_hat_macro"]:.7f} (t={second_macro.tvalues["Q_hat_macro"]:.2f})')
        
        if len(iv_cols) > 1:
            resid_m = sub2['log_return'] - second_macro.params['const'] - second_macro.params['Q_hat_macro'] * sub2['Q'] - second_macro.params['lagR'] * sub2['lagR']
            j_reg_m = sm.OLS(resid_m, sm.add_constant(sub2[iv_cols + ['lagR']])).fit()
            j_m = len(sub2) * j_reg_m.rsquared
            j_df_m = len(iv_cols) - 1
            j_p_m = 1 - stats.chi2.cdf(j_m, j_df_m)
            print(f'\n  Hansen J: {j_m:.3f} (p={j_p_m:.3f})')
    else:
        print(f'\n  WEAK first stage — macro instruments alone insufficient')
        print(f'  Use macro + lagged flows as primary specification')

# ─── E. PLACEBO TESTS FOR NEW INSTRUMENTS ───
print(f'\n\n  E. PLACEBO: Do macro instruments predict non-BTC assets?')
print(f'  {"="*60}')

for asset_ticker, asset_name in [('GLD', 'Gold'), ('SPY', 'S&P 500')]:
    try:
        asset = yf.download(asset_ticker, start='2024-01-01', progress=False, auto_adjust=True)
        asset.columns = asset.columns.get_level_values(0)
        asset.index = asset.index.tz_localize(None)
        asset['ret'] = np.log(asset['Close'] / asset['Close'].shift(1))
        asset['date'] = asset.index
        
        temp = df.merge(asset[['date', 'ret']], on='date', how='inner')
        
        for col, name in zip(iv_cols, iv_names):
            lag_col = f'lag_{col.replace("lag_", "")}'
            if lag_col in temp.columns:
                use_col = lag_col
            elif col in temp.columns:
                use_col = col
            else:
                continue
            sub_p = temp.dropna(subset=['ret', use_col])
            if len(sub_p) < 30:
                continue
            m_p = sm.OLS(sub_p['ret'], sm.add_constant(sub_p[[use_col]])).fit(
                cov_type='HAC', cov_kwds={'maxlags': 5})
            sig = '***' if abs(m_p.tvalues[use_col]) > 2.58 else '**' if abs(m_p.tvalues[use_col]) > 1.96 else '*' if abs(m_p.tvalues[use_col]) > 1.64 else ''
            status = 'FAIL (predicts non-BTC)' if abs(m_p.tvalues[use_col]) > 1.96 else 'PASS'
            print(f'  {name:<15} → {asset_name:<10} t={m_p.tvalues[use_col]:>6.2f}{sig:<3} {status}')
    except:
        pass

# ═══════════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════════
print(f'\n{"="*70}')
print(f'  COMPARISON OF ALL IV ESTIMATES')
print(f'{"="*70}')
print(f'  {"Instrument":<30} {"b(Q)":<14} {"t":<8} {"F-stat":<8}')
print(f'  {"-"*30} {"-"*14} {"-"*8} {"-"*8}')
print(f'  {"OLS":<30} {"0.0000407":<14} {"10.38":<8} {"n/a":<8}')
print(f'  {"Lagged US flows":<30} {"0.0000195":<14} {"2.65":<8} {"89.5":<8}')

if has_jpy and first_jpy.fvalue > 5:
    print(f'  {"JPY carry trade":<30} {second_jpy.params["Q_hat_jpy"]:<14.7f} {second_jpy.tvalues["Q_hat_jpy"]:<8.2f} {first_jpy.fvalue:<8.1f}')
if has_dxy and first_dxy.fvalue > 5:
    print(f'  {"DXY dollar index":<30} {second_dxy.params["Q_hat_dxy"]:<14.7f} {second_dxy.tvalues["Q_hat_dxy"]:<8.2f} {first_dxy.fvalue:<8.1f}')
if has_btcc:
    print(f'  {"Canadian ETF":<30} {"0.0000035":<14} {"0.19":<8} {"63.9":<8}')
print(f'  {"All combined":<30} {second_all.params["Q_hat_all"]:<14.7f} {second_all.tvalues["Q_hat_all"]:<8.2f} {first_all.fvalue:<8.1f}')

if len(iv_cols) >= 1 and first_macro.fvalue > 5:
    print(f'  {"Macro only (no lag flow)":<30} {second_macro.params["Q_hat_macro"]:<14.7f} {second_macro.tvalues["Q_hat_macro"]:<8.2f} {first_macro.fvalue:<8.1f}')

print(f'\n  Hansen J (all instruments): {j_stat:.3f} (p={j_pvalue:.3f})')
print(f'{"="*70}')

df.to_csv('btc_etf_regression_data_v3.csv', index=False)
print(f'  Saved: btc_etf_regression_data_v3.csv')
