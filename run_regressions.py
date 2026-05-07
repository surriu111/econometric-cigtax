"""
Estimate 5 specifications of the cigarette demand model using only the cleaned panel:
  (1) Pooled OLS:  ln(Q) = b0 + b1*ln(P) + u
  (2) +tax share:  ln(Q) = b0 + b1*ln(P) + b2*tax_share + u
  (3) +State FE
  (4) +State FE + Year FE   [PREFERRED two-way FE]
  (5) IV / 2SLS: ln(real_total_tax) instruments ln(real_price), with State+Year FE

SEs clustered at state level (51 clusters).
"""
import pandas as pd
import numpy as np
import statsmodels.api as sm
import warnings; warnings.filterwarnings("ignore")

df = pd.read_csv("panel_with_real_prices.csv").sort_values(['State','Year']).reset_index(drop=True)
df['tax_share'] = df['tax_percent_retail_price'] / 100.0

def cluster_ols(y, X, g):
    return sm.OLS(y, X).fit(cov_type='cluster', cov_kwds={'groups': g})

state_d = pd.get_dummies(df['State'], prefix='s', drop_first=True).astype(float)
year_d  = pd.get_dummies(df['Year'],  prefix='y', drop_first=True).astype(float)

results = {}

# (1) Pooled OLS
X = sm.add_constant(df[['ln_real_price']])
results['(1)'] = cluster_ols(df['ln_consumption'], X, df['State'])

# (2) + tax share
X = sm.add_constant(df[['ln_real_price','tax_share']])
results['(2)'] = cluster_ols(df['ln_consumption'], X, df['State'])

# (3) State FE
X = sm.add_constant(pd.concat([df[['ln_real_price','tax_share']], state_d], axis=1))
results['(3)'] = cluster_ols(df['ln_consumption'], X, df['State'])

# (4) State + Year FE
X = sm.add_constant(pd.concat([df[['ln_real_price','tax_share']], state_d, year_d], axis=1))
results['(4)'] = cluster_ols(df['ln_consumption'], X, df['State'])

# (5) IV/2SLS manually (so we can use the same OLS infrastructure with cluster SE)
# Step 1: regress ln_real_price on ln_real_tax + controls + FEs -> get fitted values
fs_X = sm.add_constant(pd.concat([df[['ln_real_tax','tax_share']], state_d, year_d], axis=1))
fs   = cluster_ols(df['ln_real_price'], fs_X, df['State'])
df['ln_price_hat'] = fs.fittedvalues

# Step 2: regress ln_consumption on fitted price + controls + FEs
ss_X = sm.add_constant(pd.concat([df[['ln_price_hat','tax_share']], state_d, year_d], axis=1))
results['(5)'] = cluster_ols(df['ln_consumption'], ss_X, df['State'])

# ---- Print summary ----
def fmt(coef, se, sig):
    s = "***" if sig < 0.01 else "**" if sig < 0.05 else "*" if sig < 0.10 else ""
    return f"{coef:>7.3f}{s:<3}"

def se_fmt(se): return f"({se:>5.3f})"

rows = ['ln(real_price)', '', 'tax_share', '', 'Constant', '']
table_data = {k: ['']*6 for k in results}

for k, m in results.items():
    # price coefficient
    pname = 'ln_real_price' if k != '(5)' else 'ln_price_hat'
    table_data[k][0] = fmt(m.params[pname], m.bse[pname], m.pvalues[pname])
    table_data[k][1] = se_fmt(m.bse[pname])
    if 'tax_share' in m.params.index:
        table_data[k][2] = fmt(m.params['tax_share'], m.bse['tax_share'], m.pvalues['tax_share'])
        table_data[k][3] = se_fmt(m.bse['tax_share'])
    table_data[k][4] = fmt(m.params['const'], m.bse['const'], m.pvalues['const'])
    table_data[k][5] = se_fmt(m.bse['const'])

# Build & print
out = pd.DataFrame(table_data, index=rows)
print("="*78)
print("REGRESSION RESULTS — Dependent variable: ln(Q) = ln(pack sales per capita)")
print("State-clustered SE in parentheses;  *** p<0.01, ** p<0.05, * p<0.10")
print("="*78)
print(out.to_string())
print()
extras = pd.DataFrame({
    '(1)':[ 'No','No','No','OLS', f"{results['(1)'].nobs:.0f}", f"{results['(1)'].rsquared:.3f}"],
    '(2)':[ 'No','No','No','OLS', f"{results['(2)'].nobs:.0f}", f"{results['(2)'].rsquared:.3f}"],
    '(3)':['Yes','No','No','OLS', f"{results['(3)'].nobs:.0f}", f"{results['(3)'].rsquared:.3f}"],
    '(4)':['Yes','Yes','No','OLS', f"{results['(4)'].nobs:.0f}", f"{results['(4)'].rsquared:.3f}"],
    '(5)':['Yes','Yes','Yes','2SLS', f"{results['(5)'].nobs:.0f}", f"{results['(5)'].rsquared:.3f}"],
}, index=['State FE','Year FE','IV (tax)','Estimator','N','R-squared'])
print(extras.to_string())

# IV first-stage F
ftest = fs.f_test('ln_real_tax = 0')
fF = float(np.array(ftest.fvalue).ravel()[0])
print(f"\nFirst-stage F on excluded instrument (ln_real_tax) = {fF:.1f}")
print(f"First-stage coef on ln_real_tax = {fs.params['ln_real_tax']:.3f}  "
      f"(SE {fs.bse['ln_real_tax']:.3f})  p = {fs.pvalues['ln_real_tax']:.4f}")

# ---- Save numerical results for use in the report ----
import json
out_dict = {
    'spec1': {'b': results['(1)'].params['ln_real_price'],
              'se': results['(1)'].bse['ln_real_price']},
    'spec2': {'b': results['(2)'].params['ln_real_price'],
              'se': results['(2)'].bse['ln_real_price']},
    'spec3': {'b': results['(3)'].params['ln_real_price'],
              'se': results['(3)'].bse['ln_real_price']},
    'spec4': {'b': results['(4)'].params['ln_real_price'],
              'se': results['(4)'].bse['ln_real_price']},
    'spec5': {'b': results['(5)'].params['ln_price_hat'],
              'se': results['(5)'].bse['ln_price_hat']},
    'fs_F': fF,
    'fs_coef': fs.params['ln_real_tax'],
    'fs_se':   fs.bse['ln_real_tax'],
}
with open('reg_results.json','w') as f:
    json.dump(out_dict, f, indent=2, default=float)
print("\n[saved] reg_results.json")
