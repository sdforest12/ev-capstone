"""Capstone models: What drives U.S. EV sales?
Target: log of quarterly BEV registrations (Ember), 2013Q1-2026Q3.
Train 2013Q1-2023Q4 (44 quarters); test 2024Q1-2026Q3 (11 quarters).
"""
import sys, json, warnings
import numpy as np, pandas as pd
from scipy.optimize import curve_fit
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
warnings.filterwarnings('ignore')

DATA, OUT = sys.argv[1], sys.argv[2]
q = pd.read_csv(DATA)
q = q[q.quarter >= '2013Q1'].reset_index(drop=True)
q['y'] = np.log(q.bev)
q['t'] = np.arange(len(q))
q['qtr'] = q.quarter.str[-1].astype(int)
for k in (2, 3, 4):
    q[f'Q{k}'] = (q.qtr == k).astype(int)
q['bev_share'] = 100 * q.bev / q.all_vehicles
DRIVERS = ['gas_price', 'auto_loan_rate', 'consumer_sentiment', 'unemployment', 'vehicle_sales_saar']
for c in DRIVERS:
    q['d_' + c] = q[c].diff()
q['g'] = q.y.diff()                      # quarterly growth of log BEV
FEATS = DRIVERS + ['d_' + c for c in DRIVERS] + ['Q2', 'Q3', 'Q4', 'covid_shock', 't']
EXOG = DRIVERS + ['Q2', 'Q3', 'Q4', 'covid_shock']
TEST0 = q.index[q.quarter == '2024Q1'][0]
N = len(q)

# ---------- helpers ----------
def own_nn_fit_predict(Xtr, ytr, Xte, seeds=10, hidden=8, epochs=3000, lr=0.01, l2=1e-3):
    """Abraham's own one-hidden-layer network in NumPy (tanh, Adam, L2), averaged over seeds."""
    preds = []
    for s in range(seeds):
        rng = np.random.default_rng(s)
        W1 = rng.normal(0, 0.3, (Xtr.shape[1], hidden)); b1 = np.zeros(hidden)
        W2 = rng.normal(0, 0.3, (hidden, 1)); b2 = np.zeros(1)
        params = [W1, b1, W2, b2]; m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
        Y = ytr.reshape(-1, 1)
        for ep in range(1, epochs + 1):
            H = np.tanh(Xtr @ W1 + b1); P = H @ W2 + b2
            dP = 2 * (P - Y) / len(Y)
            gW2 = H.T @ dP + l2 * W2; gb2 = dP.sum(0)
            dH = dP @ W2.T * (1 - H ** 2)
            gW1 = Xtr.T @ dH + l2 * W1; gb1 = dH.sum(0)
            for i, gr in enumerate([gW1, gb1, gW2, gb2]):
                m[i] = 0.9 * m[i] + 0.1 * gr; v[i] = 0.999 * v[i] + 0.001 * gr ** 2
                params[i] -= lr * (m[i] / (1 - 0.9 ** ep)) / (np.sqrt(v[i] / (1 - 0.999 ** ep)) + 1e-8)
            W1, b1, W2, b2 = params
        preds.append((np.tanh(Xte @ W1 + b1) @ W2 + b2).ravel())
    return np.mean(preds, axis=0)

def growth_model(name, tr, te):
    """Fit a growth model on rows tr, predict growth for rows te (drivers known)."""
    tr = [i for i in tr if i > 0]
    Xtr, ytr, Xte = q.loc[tr, FEATS].values, q.loc[tr, 'g'].values, q.loc[te, FEATS].values
    sc = StandardScaler().fit(Xtr); Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    ym = ytr.mean()
    if name == 'Ridge':
        mdl = RidgeCV(alphas=np.logspace(-2, 3, 30)).fit(Xtr_s, ytr); return mdl.predict(Xte_s), mdl
    if name == 'XGBoost':
        mdl = XGBRegressor(n_estimators=300, max_depth=2, learning_rate=0.05, subsample=0.8,
                           colsample_bytree=0.8, min_child_weight=3, random_state=0).fit(Xtr_s, ytr)
        return mdl.predict(Xte_s), mdl
    if name == 'Neural network (own)':
        return own_nn_fit_predict(Xtr_s, ytr - ym, Xte_s) + ym, None

def cum_from(level0, growth):
    return level0 + np.cumsum(growth)

def arimax_fit(tr_idx):
    best = None
    for p in (0, 1, 2):
        for qq in (0, 1):
            try:
                r = SARIMAX(q.loc[tr_idx, 'y'].values, exog=q.loc[tr_idx, EXOG].values, order=(p, 1, qq),
                            trend='c').fit(disp=False)
                if best is None or r.aic < best[0].aic: best = (r, (p, 1, qq))
            except Exception:
                pass
    return best

def logistic(t, K, r, t0):
    return K / (1 + np.exp(-r * (t - t0)))

# ---------- 1. fixed-origin forecasts (train through 2023Q4, forecast 2024Q1-2026Q3) ----------
tr = q.index[:TEST0]; te = q.index[TEST0:]
y_last = q.loc[tr[-1], 'y']
fc = pd.DataFrame({'quarter': q.loc[te, 'quarter'].values, 'Actual': q.loc[te, 'bev'].values})
H = len(te)
# baselines
fc['Seasonal naive'] = [q.loc[tr[-4 + (h % 4)], 'bev'] for h in range(H)]
drift = q.loc[tr, 'g'].iloc[-8:].mean()                      # average growth, last two years
fc['Drift (2-yr avg growth)'] = np.exp(y_last + drift * np.arange(1, H + 1))
tmod = np.polyfit(q.loc[tr, 't'], q.loc[tr, 'y'], 1)
fc['Log-linear trend'] = np.exp(np.polyval(tmod, q.loc[te, 't']))
popt, _ = curve_fit(logistic, q.loc[tr, 't'], q.loc[tr, 'bev_share'], p0=[30, 0.15, 50],
                    bounds=([5, 0.01, 20], [100, 1, 200]), maxfev=20000)
fc['S-curve (logistic share)'] = logistic(q.loc[te, 't'].values, *popt) / 100 * q.loc[te, 'all_vehicles'].values
# ARIMAX
ar, order = arimax_fit(tr)
fc['ARIMAX'] = np.exp(ar.forecast(H, exog=q.loc[te, EXOG].values))
# growth ML models (multi-step: predicted growth cumulated from last actual level)
fitted = {}
for name in ['Ridge', 'XGBoost', 'Neural network (own)']:
    g, mdl = growth_model(name, tr, te)
    fc[name] = np.exp(cum_from(y_last, g)); fitted[name] = mdl
MODELS = [c for c in fc.columns if c not in ('quarter', 'Actual')]

def metrics(df, rows=None):
    d = df if rows is None else df.iloc[rows]
    out = []
    for mname in MODELS:
        e = d[mname] - d.Actual
        out.append({'model': mname, 'MAPE_pct': 100 * np.mean(np.abs(e) / d.Actual),
                    'RMSE_thousands': np.sqrt(np.mean(e ** 2)) / 1000, 'bias_pct': 100 * np.mean(e / d.Actual)})
    return pd.DataFrame(out)

pre = list(range(0, 6)); shock = list(range(6, H))           # 2024Q1-2025Q2 ; 2025Q3-2026Q3
m_all = metrics(fc).add_suffix('_all').rename(columns={'model_all': 'model'})
m_pre = metrics(fc, pre).add_suffix('_pre').rename(columns={'model_pre': 'model'})
m_sh = metrics(fc, shock).add_suffix('_shock').rename(columns={'model_shock': 'model'})
fixed = m_all.merge(m_pre, on='model').merge(m_sh, on='model').round(1)

# ---------- 2. rolling one-step-ahead (expanding window, refit every quarter) ----------
roll = pd.DataFrame({'quarter': q.loc[te, 'quarter'].values, 'Actual': q.loc[te, 'bev'].values})
for mname in MODELS: roll[mname] = np.nan
for k, i in enumerate(te):
    tri = q.index[:i]; yl = q.loc[i - 1, 'y']
    roll.loc[k, 'Seasonal naive'] = q.loc[i - 4, 'bev']
    roll.loc[k, 'Drift (2-yr avg growth)'] = np.exp(yl + q.loc[tri, 'g'].iloc[-8:].mean())
    tm = np.polyfit(q.loc[tri, 't'], q.loc[tri, 'y'], 1); roll.loc[k, 'Log-linear trend'] = np.exp(np.polyval(tm, q.loc[i, 't']))
    pp, _ = curve_fit(logistic, q.loc[tri, 't'], q.loc[tri, 'bev_share'], p0=popt, bounds=([5, 0.01, 20], [100, 1, 200]), maxfev=20000)
    roll.loc[k, 'S-curve (logistic share)'] = logistic(q.loc[i, 't'], *pp) / 100 * q.loc[i, 'all_vehicles']
    r = SARIMAX(q.loc[tri, 'y'].values, exog=q.loc[tri, EXOG].values, order=order, trend='c').fit(disp=False)
    roll.loc[k, 'ARIMAX'] = np.exp(r.forecast(1, exog=q.loc[[i], EXOG].values)[0])
    for name in ['Ridge', 'XGBoost', 'Neural network (own)']:
        g, _ = growth_model(name, tri, [i]); roll.loc[k, name] = np.exp(yl + g[0])
r_all = metrics(roll).add_suffix('_all').rename(columns={'model_all': 'model'})
r_pre = metrics(roll, pre).add_suffix('_pre').rename(columns={'model_pre': 'model'})
r_sh = metrics(roll, shock).add_suffix('_shock').rename(columns={'model_shock': 'model'})
rolling = r_all.merge(r_pre, on='model').merge(r_sh, on='model').round(1)

# ---------- 3. what drives EV sales? (full sample 2013Q1-2026Q3, with policy terms) ----------
POL = ['ira_period', 'credit_expiry_rush', 'post_credit']
full = q.index[1:]
Xf = q.loc[full, FEATS + POL].values; yf = q.loc[full, 'g'].values
scf = StandardScaler().fit(Xf); rf = RidgeCV(alphas=np.logspace(-2, 3, 30)).fit(scf.transform(Xf), yf)
ridge_coef = pd.DataFrame({'feature': FEATS + POL, 'std_coef': rf.coef_}).sort_values('std_coef', key=abs, ascending=False)
xf = XGBRegressor(n_estimators=300, max_depth=2, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=3, random_state=0).fit(scf.transform(Xf), yf)
pi = permutation_importance(xf, scf.transform(Xf), yf, n_repeats=50, random_state=0)
xgb_imp = pd.DataFrame({'feature': FEATS + POL, 'perm_importance': pi.importances_mean}).sort_values('perm_importance', ascending=False)
# Full-sample ARIMAX. AIC chose ARIMA(0,1,0) with drift, which is exactly an OLS regression of
# quarterly log growth on the changes in the regressors; estimated that way with Newey-West (HAC) errors.
# ira_period is left out here: its end (2025Q4) coincides with post_credit's start, so they are not separable.
import statsmodels.api as sm
EXOGP = EXOG + ['credit_expiry_rush', 'post_credit']
D = q[EXOGP].diff().iloc[1:]
ols = sm.OLS(q.g.iloc[1:].values, sm.add_constant(D.values)).fit(cov_type='HAC', cov_kwds={'maxlags': 2})
ar_tab = pd.DataFrame({'term': ['drift'] + EXOGP, 'coef': ols.params, 'std_err': ols.bse, 'p_value': ols.pvalues})
ar_tab['pct_effect'] = 100 * (np.exp(ar_tab.coef) - 1)
sigma = np.sqrt(ols.scale)

# combined driver ranking (the five economic drivers; level + change terms pooled)
rk = []
for c in DRIVERS:
    rc = ridge_coef.set_index('feature').std_coef
    xi = xgb_imp.set_index('feature').perm_importance
    rk.append({'driver': c, 'ridge_abs': abs(rc[c]) + abs(rc['d_' + c]), 'xgb_perm': xi[c] + xi['d_' + c],
               'arimax_p': float(ar_tab.set_index('term').p_value[c])})
rank = pd.DataFrame(rk)
rank['rank_ridge'] = rank.ridge_abs.rank(ascending=False); rank['rank_xgb'] = rank.xgb_perm.rank(ascending=False)
rank['rank_arimax'] = rank.arimax_p.rank(); rank['avg_rank'] = rank[['rank_ridge', 'rank_xgb', 'rank_arimax']].mean(axis=1)
rank = rank.sort_values('avg_rank')

# ---------- 4. 2027 scenarios: gas price paths (other drivers held at 2026Q3 values, no tax credit) ----------
last = q.iloc[-1]
fut_q = ['2026Q4', '2027Q1', '2027Q2', '2027Q3', '2027Q4']
b = dict(zip(['drift'] + EXOGP, ols.params))
scen = {}
for label, gas in [('Low gas ($3.25)', 3.25), ('Current gas ($4.25)', 4.25), ('High gas ($5.00)', 5.00)]:
    y = q.y.iloc[-1]; prev = {c: last[c] for c in EXOGP}; rows = []
    for h, fq in enumerate(fut_q, 1):
        k = int(fq[-1]); cur = dict(prev); cur['gas_price'] = gas
        cur.update({'Q2': int(k == 2), 'Q3': int(k == 3), 'Q4': int(k == 4), 'covid_shock': 0,
                    'credit_expiry_rush': 0, 'post_credit': 1})
        y = y + b['drift'] + sum(b[c] * (cur[c] - prev[c]) for c in EXOGP)
        half = 1.2816 * sigma * np.sqrt(h)
        rows.append({'quarter': fq, 'forecast': np.exp(y), 'lo80': np.exp(y - half), 'hi80': np.exp(y + half)})
        prev = cur
    scen[label] = pd.DataFrame(rows)
scen_df = pd.concat([d.assign(scenario=k) for k, d in scen.items()])
scen_2027 = scen_df[scen_df.quarter.str.startswith('2027')].groupby('scenario')[['forecast', 'lo80', 'hi80']].sum().round(-3)

# ---------- save ----------
fc.round(0).to_csv(f'{OUT}/fixed_origin_forecasts.csv', index=False)
roll.round(0).to_csv(f'{OUT}/rolling_one_step_forecasts.csv', index=False)
fixed.to_csv(f'{OUT}/metrics_fixed_origin.csv', index=False)
rolling.to_csv(f'{OUT}/metrics_rolling.csv', index=False)
ridge_coef.round(4).to_csv(f'{OUT}/drivers_ridge_coefficients.csv', index=False)
xgb_imp.round(5).to_csv(f'{OUT}/drivers_xgb_permutation.csv', index=False)
ar_tab.round(4).to_csv(f'{OUT}/drivers_arimax_full_sample.csv', index=False)
rank.round(4).to_csv(f'{OUT}/driver_ranking.csv', index=False)
scen_df.round(0).to_csv(f'{OUT}/scenarios_2027.csv', index=False)
json.dump({'arimax_order': order, 'logistic_params_K_r_t0': [float(x) for x in popt],
           'train': [q.quarter[0], q.quarter[TEST0 - 1]], 'test': [q.quarter[TEST0], q.quarter[N - 1]],
           'n_train': int(TEST0), 'n_test': int(N - TEST0), 'ridge_alpha_full': float(rf.alpha_), 'arimax_full_sigma': float(sigma), 'arimax_full_r2': float(ols.rsquared)},
          open(f'{OUT}/run_info.json', 'w'), indent=1)
pd.set_option('display.width', 250)
print('ARIMAX order', order, 'logistic', np.round(popt, 3))
print('\nFIXED-ORIGIN\n', fixed.to_string()); print('\nROLLING\n', rolling.to_string())
print('\n', fc.round(-2).to_string())
print('\nRIDGE\n', ridge_coef.round(4).to_string()); print('\nXGB\n', xgb_imp.round(5).to_string())
print('\nARIMAX full\n', ar_tab.round(4).to_string()); print('\nRANK\n', rank.round(3).to_string()); print('sigma', sigma, 'R2', ols.rsquared); print('\nSCEN 2027 totals\n', scen_2027)
