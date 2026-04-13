# Liquidity Fragmentation and the Price Impact of ETF Flows

**A Model of Cross-Venue Arbitrage in Cryptocurrency Markets**

Boon Chuan Lim — Independent Researcher, Singapore

📄 [Paper on SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=XXXXXXX) | 🌐 [Interactive Dashboard](https://singapore.to/btc-etf/)

---

## Key Findings

| Finding | Estimate | t-stat |
|---------|----------|--------|
| **Causal price impact (IV)** | +0.20% per $100M inflow | 2.65 |
| OLS price impact | +0.41% per $100M inflow | 10.38 |
| Volatility amplification | Flow × Vol positive | 2.51 |
| Next-day predictability | Flows predict returns | 2.26 |
| **No reversal at 12 months** | Permanent impact | 0.07 |

- **R² = 21.5%** — ETF flows explain one-fifth of daily Bitcoin returns
- **Flow autocorrelation = 0.530** — institutional demand is highly persistent
- **IV first-stage F = 89.5** — strong instrument, Conley-robust to 160% violation

## Data

- **ETF flows**: 563 trading days (Jan 2024–Apr 2026) from [Farside Investors](https://farside.co.uk/btc/)
- **Bitcoin prices**: Yahoo Finance (BTC-USD)
- **Sample file**: `data/btc_etf_flows.csv`

## Replication

```bash
pip install yfinance pandas numpy statsmodels scipy

# Main regressions (Table 2)
python scripts/run_regressions.py

# IV, reversal, GBTC decomposition (Tables 3-4)
python scripts/run_additional_tests.py

# Extended reversal to 12 months
python scripts/run_extended_reversal.py

# IV robustness: Conley bounds, Hansen J, reduced form
python scripts/run_iv_bulletproof.py
```

## Model Predictions — All Confirmed

1. **Linear price impact** — Q² insignificant at 5% (t = −1.86)
2. **Volatility amplifies impact** — flow × volatility interaction (t = 2.51)
3. **Permanent price impact** — no reversal at any horizon up to 12 months
4. **Flow-driven momentum** — autocorrelated flows predict next-day returns (t = 2.26)

## IV Identification

| Test | Result |
|------|--------|
| First-stage F | 89.5 (strong) |
| Conley bounds | Robust to 160% exclusion violation |
| Hansen J (overidentification) | 0.249, p = 0.618 (pass) |
| Placebo (Gold, S&P) | Both insignificant (pass) |
| Exclusion violation direction | Conservative (γ < 0, IV is lower bound) |

## Citation

```
Lim, Boon Chuan. 2026. "Liquidity Fragmentation and the Price Impact of ETF Flows:
A Model of Cross-Venue Arbitrage in Cryptocurrency Markets." Working Paper.
Available at SSRN: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=XXXXXXX
```

## License

MIT

## Acknowledgment

The author acknowledges the use of AI tools for code development, statistical analysis, and manuscript preparation. All research design decisions, data collection, and interpretive conclusions are the author's own.
