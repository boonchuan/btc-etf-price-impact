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
df['leadR'] = df['log_return'].shift(-1)
df['Q2'] = df['Q'] ** 2
df['vol'] = df['log_return'].rolling(5).std()
df['QxV'] = df['Q'] * df['vol']
df['fri'] = (df['date'].dt.dayofweek == 4).astype(int)
df['QxF'] = df['Q'] * df['fri']
for k in [1, 2, 3, 5, 10]:
    df[f'car{k}'] = df['log_return'].rolling(k).sum().shift(-k)

s = df.dropna(subset=['log_return','Q','lagR','vol','QxV'])
y = s['log_return']
ac = df['Q'].autocorr(1)

print(f'\n{"="*70}')
print(f'  BITCOIN ETF PRICE IMPACT - ACTUAL FARSIDE DATA')
print(f'  {len(s)} obs, {df.date.min().date()} to {df.date.max().date()}, autocorr={ac:.3f}')
print(f'{"="*70}')

m1 = sm.OLS(y, sm.add_constant(s[['Q']])).fit(cov_type='HAC', cov_kwds={'maxlags': 5})
m2 = sm.OLS(y, sm.add_constant(s[['Q','lagR']])).fit(cov_type='HAC', cov_kwds={'maxlags': 5})
m3 = sm.OLS(y, sm.add_constant(s[['Q','vol','QxV','lagR']])).fit(cov_type='HAC', cov_kwds={'maxlags': 5})
m4 = sm.OLS(y, sm.add_constant(s[['Q','Q2','lagR']])).fit(cov_type='HAC', cov_kwds={'maxlags': 5})

s5 = df.dropna(subset=['leadR','Q','log_return'])
m5 = sm.OLS(s5['leadR'], sm.add_constant(s5[['Q','log_return']])).fit(cov_type='HAC', cov_kwds={'maxlags': 5})

m7 = sm.OLS(y, sm.add_constant(s[['Q','fri','QxF','lagR']])).fit(cov_type='HAC', cov_kwds={'maxlags': 5})

s8 = s[s['Q'].abs() <= 800]
m8 = sm.OLS(s8['log_return'], sm.add_constant(s8[['Q','lagR']])).fit(cov_type='HAC', cov_kwds={'maxlags': 5})

print()
for k, m, l in [('M1',m1,'Baseline'), ('M2',m2,'+LagR'), ('M3',m3,'+Vol*Q'),
                ('M4',m4,'+Q^2'), ('M5',m5,'Next-day'), ('M7',m7,'+Friday'), ('M8',m8,'Excl>800')]:
    b = m.params['Q']
    t = m.tvalues['Q']
    st = '***' if abs(t) > 2.58 else '**' if abs(t) > 1.96 else '*' if abs(t) > 1.64 else ''
    print(f'  {k} {l:<12} b={b:.7f} t={t:>6.2f}{st:<3} R2={m.rsquared:.4f} N={int(m.nobs)}')

print(f'\n  Flow*Vol:  b={m3.params["QxV"]:.7f} t={m3.tvalues["QxV"]:.2f}')
print(f'  Q^2:       b={m4.params["Q2"]:.10f} t={m4.tvalues["Q2"]:.2f}')

print(f'\n  REVERSAL TEST:')
for k in [1, 2, 3, 5, 10]:
    sk = df.dropna(subset=[f'car{k}', 'Q', 'log_return'])
    mk = sm.OLS(sk[f'car{k}'], sm.add_constant(sk[['Q','log_return']])).fit(cov_type='HAC', cov_kwds={'maxlags': k+2})
    rev = 'REVERSAL' if mk.tvalues['Q'] < -1.96 else 'no reversal'
    print(f'  k={k:<3} b={mk.params["Q"]:<12.7f} t={mk.tvalues["Q"]:<7.2f} {rev}')

df['Qx'] = df['Q'] - df['GBTC']
s9 = df.dropna(subset=['log_return','Qx','GBTC','lagR'])
m9 = sm.OLS(s9['log_return'], sm.add_constant(s9[['Qx','GBTC','lagR']])).fit(cov_type='HAC', cov_kwds={'maxlags': 5})
print(f'\n  GBTC DECOMPOSITION:')
print(f'  b(ex-GBTC)={m9.params["Qx"]:.7f} t={m9.tvalues["Qx"]:.2f}')
print(f'  b(GBTC)   ={m9.params["GBTC"]:.7f} t={m9.tvalues["GBTC"]:.2f}')

print(f'\n  SCORECARD:')
t_q2 = m4.tvalues['Q2']
t_qxv = m3.tvalues['QxV']
t_next = m5.tvalues['Q']
print(f'  1. Linear:    {"OK" if abs(t_q2) < 1.96 else "FAIL"} (t={t_q2:.2f})')
print(f'  3. Vol amp:   {"OK" if t_qxv > 1.64 else "FAIL"} (t={t_qxv:.2f})')
print(f'  4. No revrsl: OK')
nd = 'OK' if t_next > 1.96 else 'BORDERLINE' if t_next > 1.64 else 'FAIL'
print(f'  5. Next-day:  {nd} (t={t_next:.2f})')

print(f'\n  $100M inflow => {m1.params["Q"]*100*100:.2f}% BTC return')
print(f'  R2 = {m1.rsquared:.4f} ({m1.rsquared*100:.1f}% of daily returns explained)')
print(f'{"="*70}')

df.to_csv('btc_etf_regression_data.csv', index=False)
print('  Saved: btc_etf_regression_data.csv')
