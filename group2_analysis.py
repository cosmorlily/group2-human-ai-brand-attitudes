"""
How the Order of Human-AI Collaboration Shapes Brand Attitudes on Social Media
Group 2 - data analysis (Python port of Group2DataAnalysis_v2.Rmd + open tasks)

Conditions (between subjects):
    IV = 1  Human-AI  (created by social media team, then refined with AI)
    IV = 0  AI-Human  (generated with AI, then edited by social media team)

Data: data/CleanedVersion_deidentified.csv (CleanedVersion.csv without
      participantId / ResponseId; one row per participant, renamed
      variables as in the Rmd).

Run:  python group2_analysis.py            (needs pandas numpy scipy statsmodels matplotlib openpyxl)

Sections
  1   Load data
  2   Cleaning
  3   Exclusions
  4   IV coding
  5   Composite variables
  6   Reliability
  6b  Manipulation check  -> robustness sample (N = 99)
  7   Descriptives                        (Selin - placeholder only)
  8   H1  independent-samples t-test
  9   H2  mediation (5,000 bootstrap)
  9b  ROBUSTNESS: H1 + H2 rerun on the manipulation-check sample   [task 1]
  10  Exploratory moderation by attitude toward AI                  [task 2]
  11  Results tables and figures                                    [task 3]
  12  Export                                                        [task 3]
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)

SEED = 20261017
N_BOOT = 5000
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)


def header(txt):
    print("\n" + "=" * 60 + f"\n{txt}\n" + "=" * 60)


# ==================================================
# 1. Load data
# ==================================================
header("1. Load data")
raw = pd.read_csv(HERE / "data" / "CleanedVersion_deidentified.csv")
print(f"Rows read: {len(raw)}")

# ==================================================
# 2. Cleaning
# ==================================================
raw.columns = raw.columns.str.strip()
# Age has typos such as "24." -> keep digits only
raw["Age"] = pd.to_numeric(raw["Age"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")

AI_ITEMS = [f"Perception_of_AI_{i}" for i in range(1, 5)]
CRED_ITEMS = [f"Credibility_of_the_post_{i}" for i in range(1, 4)]
BRAND_ITEMS = [f"Perception_of_Brand_{i}" for i in range(1, 6)]
num_cols = AI_ITEMS + CRED_ITEMS + BRAND_ITEMS + [
    "Status", "Finished", "AttentionCheck", "ManipulationCheck", "Gender"]
raw[num_cols] = raw[num_cols].apply(pd.to_numeric, errors="coerce")

# ==================================================
# 3. Exclusions
# ==================================================
header("3. Exclusions")
print("Status:", raw["Status"].value_counts().to_dict())
print("Finished:", raw["Finished"].value_counts().to_dict())
print("Attention check passed (==7):", (raw["AttentionCheck"] == 7).value_counts().to_dict())

complete = raw[(raw["Status"] == 0) & (raw["Finished"] == 1)].dropna(
    subset=AI_ITEMS + CRED_ITEMS + BRAND_ITEMS + ["case"]).copy()   # preregistered rule
df = complete[complete["AttentionCheck"] == 7].copy()               # main sample
print(f"Complete responses (preregistered rule): N = {len(complete)}")
print(f"+ attention check passed (main sample):  N = {len(df)}")

# RESULT: 120 complete responses (Status = 0, Finished = 1, no missing scale items).
#   6 failed the attention check -> main sample N = 114 (AI-Human 59, Human-AI 55).
#   Excluding attention-check failures was NOT preregistered (prereg. rule = only
#   incomplete responses), so the N = 120 sample is kept as a sensitivity check (9b).


# ==================================================
# 4./5./6. IV, composites, reliability  (applied to every sample)
# ==================================================
def cronbach_alpha(items: pd.DataFrame) -> float:
    k = items.shape[1]
    return k / (k - 1) * (1 - items.var(ddof=1).sum() / items.sum(axis=1).var(ddof=1))


def prepare(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["IV"] = d["case"].map({"Human-AI": 1, "AI-Human": 0})
    d["condition"] = pd.Categorical(d["case"], categories=["AI-Human", "Human-AI"])
    d["credibility"] = d[CRED_ITEMS].mean(axis=1)
    d["brand_attitude"] = d[BRAND_ITEMS].mean(axis=1)
    d["ai_attitude"] = d[AI_ITEMS].mean(axis=1)
    # Manipulation check: Human-AI -> 4 ("human created, AI refined"),
    #                     AI-Human -> 1 ("AI generated, human edited")
    d["ManipPass"] = ((d["IV"] == 1) & (d["ManipulationCheck"] == 4)) | \
                     ((d["IV"] == 0) & (d["ManipulationCheck"] == 1))
    return d


df = prepare(df)
complete = prepare(complete)

header("4./5. IV coding and composites (main sample)")
print(df["condition"].value_counts().sort_index().to_string())
for v in ["credibility", "brand_attitude", "ai_attitude"]:
    print(f"{v:<16} M = {df[v].mean():.2f} | SD = {df[v].std():.2f}")

header("6. Reliability (Cronbach's alpha, main sample)")
alphas = {
    "credibility": cronbach_alpha(df[CRED_ITEMS]),
    "brand_attitude": cronbach_alpha(df[BRAND_ITEMS]),
    "ai_attitude": cronbach_alpha(df[AI_ITEMS]),
}
for k, a in alphas.items():
    print(f"{k:<16} alpha = {a:.3f}")

# RESULT: credibility alpha = .902, brand attitude alpha = .983, AI attitude alpha = .957.
#   All well above .70 -> averaging the items into one score per scale is justified.
#   Composite means (main sample): credibility M = 5.00 (SD 1.29), brand attitude
#   M = 5.00 (SD 1.56), AI attitude M = 6.02 (SD 2.73, on a 1-10 scale).
#   Brand attitude alpha of .98 is very high: the 5 items are close to redundant,
#   which is common for semantic-differential attitude scales (Spears & Singh 2004).

# ==================================================
# 6b. Manipulation check
# ==================================================
header("6b. Manipulation check")
print(pd.crosstab(df["condition"], df["ManipulationCheck"],
                  rownames=["Condition"], colnames=["Answer"]))
print(pd.crosstab(df["condition"], df["ManipPass"], rownames=["Condition"], colnames=["Passed"]))
# Did the answers differ by condition? A small p means participants noticed which
# label they saw -> manipulation worked.
# Main test = Fisher's exact test on the full 2 x 4 table (condition x answer),
# identical to R's fisher.test(table(raw$IV_factor, raw$ManipulationCheck)).
# Fisher, not chi-square, because several cells are tiny (e.g. 1, 0, 3) and the
# chi-square approximation is unreliable when expected counts are < 5.
# scipy's fisher_exact only does 2 x 2, so the 2 x c version is computed below by
# enumerating every table with the same row and column totals.
# Chi-square is printed only as a cross-check; df = (2 - 1) x (4 - 1) = 3.
from math import comb
from itertools import product


def fisher_exact_2xc(table):
    """Exact Fisher test for a 2 x c table (same p-value as R's fisher.test)."""
    table = np.asarray(table, dtype=int)
    cols, r1 = table.sum(axis=0), table[0].sum()
    denom = comb(int(table.sum()), int(r1))

    def prob(row):
        num = 1
        for c, a in zip(cols, row):
            num *= comb(int(c), int(a))
        return num / denom

    p_obs = prob(table[0])
    p_val = 0.0
    for row in product(*[range(int(c) + 1) for c in cols[:-1]]):
        last = r1 - sum(row)
        if 0 <= last <= cols[-1]:
            pr = prob((*row, last))
            if pr <= p_obs * (1 + 1e-7):   # same tolerance as R
                p_val += pr
    return min(p_val, 1.0)


answer_tbl = pd.crosstab(df["condition"], df["ManipulationCheck"])
p_fisher = fisher_exact_2xc(answer_tbl.values)
chi2, p_chi, dof, expected = stats.chi2_contingency(answer_tbl)
print(f"Fisher exact (condition x answer, 2 x {answer_tbl.shape[1]}): p = {p_fisher:.2e}")
print(f"  cross-check: chi2({dof}) = {chi2:.2f}, p = {p_chi:.2e}; "
      f"{(expected < 5).sum()} of {expected.size} cells have expected count < 5")

df_mc = df[df["ManipPass"]].copy()
print(f"Robustness sample (passed manipulation check): N = {len(df_mc)}")
print(df_mc["condition"].value_counts().sort_index().to_string())

# RESULT: the manipulation worked. Answers depend strongly on the condition
#   (Fisher's exact test, 2 x 4 condition x answer table: p < .001 [1.5e-22]).
#   Chi-square cross-check agrees (chi2(3) = 83.84, p < .001), but 4 of 8 cells
#   have expected counts < 5, so Fisher is the test to report (as in the Rmd).
#   The percentages below are pass rates per condition (2 groups); the test itself
#   compares all 4 answer options -> df = (2 - 1) x (4 - 1) = 3.
#   AI-Human: 52 of 59 (88%) correctly chose "AI generated, human edited".
#   Human-AI: 47 of 55 (85%) correctly chose "human created, AI refined".
#   Pass rates do not differ between conditions, so dropping the 15 who failed
#   does not unbalance the groups. Robustness sample N = 99 (AI-Human 52, Human-AI 47).

# ==================================================
# 7. Descriptives  -> Selin
# ==================================================


# ==================================================
# 8. / 9.  Analysis functions (used for main sample AND robustness sample)
# ==================================================
def cohens_d(x, y):
    nx, ny = len(x), len(y)
    sp = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / (nx + ny - 2))
    return (np.mean(x) - np.mean(y)) / sp


def ttest_by_condition(d, dv):
    """Welch t-test, Human-AI minus AI-Human. Returns one row of results."""
    ha = d.loc[d["IV"] == 1, dv].to_numpy()
    ah = d.loc[d["IV"] == 0, dv].to_numpy()
    t2 = stats.ttest_ind(ha, ah, equal_var=False)
    t1 = stats.ttest_ind(ha, ah, equal_var=False, alternative="greater")
    lev = stats.levene(ha, ah, center="median")   # same as car::leveneTest default
    # Welch df
    v1, v2 = ha.var(ddof=1) / len(ha), ah.var(ddof=1) / len(ah)
    dfw = (v1 + v2) ** 2 / (v1 ** 2 / (len(ha) - 1) + v2 ** 2 / (len(ah) - 1))
    diff = ha.mean() - ah.mean()
    se = np.sqrt(v1 + v2)
    tcrit = stats.t.ppf(0.975, dfw)
    return {
        "DV": dv,
        "n_HumanAI": len(ha), "M_HumanAI": ha.mean(), "SD_HumanAI": ha.std(ddof=1),
        "n_AIHuman": len(ah), "M_AIHuman": ah.mean(), "SD_AIHuman": ah.std(ddof=1),
        "Diff": diff, "CI95_low": diff - tcrit * se, "CI95_high": diff + tcrit * se,
        "t": t2.statistic, "df": dfw, "p_two_sided": t2.pvalue, "p_one_sided": t1.pvalue,
        "Cohens_d": cohens_d(ha, ah), "Levene_F": lev.statistic, "Levene_p": lev.pvalue,
    }


def ols_coefs(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def mediation(d, n_boot=N_BOOT, seed=SEED):
    """Simple mediation IV -> credibility -> brand_attitude (Hayes PROCESS model 4).
    Path estimates/p-values from OLS; indirect effect tested with a percentile
    bootstrap CI (n_boot resamples). Point estimates equal lavaan's sem()."""
    m_a = smf.ols("credibility ~ IV", data=d).fit()
    m_bc = smf.ols("brand_attitude ~ credibility + IV", data=d).fit()
    m_c = smf.ols("brand_attitude ~ IV", data=d).fit()
    a, b, c_prime, c = m_a.params["IV"], m_bc.params["credibility"], m_bc.params["IV"], m_c.params["IV"]

    rng = np.random.default_rng(seed)
    iv, m, y = d["IV"].to_numpy(float), d["credibility"].to_numpy(float), d["brand_attitude"].to_numpy(float)
    n = len(d)
    boot = np.empty((n_boot, 4))
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        ivb, mb, yb = iv[idx], m[idx], y[idx]
        one = np.ones(n)
        ab_ = ols_coefs(np.column_stack([one, ivb]), mb)[1]
        bb_, cpb = ols_coefs(np.column_stack([one, mb, ivb]), yb)[1:3]
        boot[i] = [ab_, bb_, cpb, ab_ * bb_]
    ci = np.percentile(boot, [2.5, 97.5], axis=0)

    # standardized indirect (partially standardized by SD of Y, as PROCESS)
    rows = [
        ("a  (IV -> credibility)", a, m_a.bse["IV"], m_a.pvalues["IV"], *ci[:, 0]),
        ("b  (credibility -> brand attitude | IV)", b, m_bc.bse["credibility"], m_bc.pvalues["credibility"], *ci[:, 1]),
        ("c' (direct effect)", c_prime, m_bc.bse["IV"], m_bc.pvalues["IV"], *ci[:, 2]),
        ("c  (total effect)", c, m_c.bse["IV"], m_c.pvalues["IV"], np.nan, np.nan),
        ("a*b (indirect effect)", a * b, boot[:, 3].std(ddof=1), np.nan, *ci[:, 3]),
    ]
    out = pd.DataFrame(rows, columns=["Path", "b", "SE", "p", "BootCI_low", "BootCI_high"])
    out["N"] = n
    out["R2_mediator_model"] = m_a.rsquared
    out["R2_outcome_model"] = m_bc.rsquared
    return out


def print_ttest(r):
    print(f"  {r['DV']}: Human-AI M = {r['M_HumanAI']:.2f} (SD {r['SD_HumanAI']:.2f}, n = {r['n_HumanAI']}), "
          f"AI-Human M = {r['M_AIHuman']:.2f} (SD {r['SD_AIHuman']:.2f}, n = {r['n_AIHuman']})")
    print(f"     Welch t({r['df']:.1f}) = {r['t']:.2f}, p(two-sided) = {r['p_two_sided']:.3f}, "
          f"p(one-sided) = {r['p_one_sided']:.3f}, d = {r['Cohens_d']:.2f}, "
          f"diff 95% CI [{r['CI95_low']:.2f}, {r['CI95_high']:.2f}]; Levene p = {r['Levene_p']:.3f}")


samples = {
    "Main (attention check passed)": df,
    "Robustness (+ manipulation check passed)": df_mc,
    "Sensitivity (all complete responses, prereg. rule)": complete,
}

ttests, meds = [], []
for label, d in samples.items():
    tag = "8./9." if label.startswith("Main") else "9b."
    header(f"{tag} H1 / H2 - {label} (N = {len(d)})")
    print("H1 - brand attitude; preregistered second t-test on credibility:")
    for dv in ["brand_attitude", "credibility"]:
        r = ttest_by_condition(d, dv)
        r = {"Sample": label, "N": len(d), **r}
        ttests.append(r)
        print_ttest(r)
    print(f"\nH2 - mediation, {N_BOOT} bootstrap resamples:")
    md = mediation(d)
    md.insert(0, "Sample", label)
    meds.append(md)
    print(md[["Path", "b", "SE", "p", "BootCI_low", "BootCI_high"]].round(3).to_string(index=False))

ttest_tbl = pd.DataFrame(ttests)
med_tbl = pd.concat(meds, ignore_index=True)

# --------------------------------------------------
# RESULT H1 (main sample, N = 114): NOT SUPPORTED.
#   Brand attitude: Human-AI M = 5.01 (SD 1.54) vs AI-Human M = 4.99 (SD 1.60),
#   Welch t(111.9) = 0.07, p = .944 (one-sided p = .472), d = 0.01.
#   The difference is practically zero; the 95% CI [-0.56, 0.60] rules out
#   anything larger than about half a scale point in either direction.
#   Levene p = .362 -> equal variances; Welch and Student t give the same answer.
#
# Preregistered second t-test (condition -> credibility): no significant effect,
#   t(112.0) = -1.04, p = .299, d = -0.20. Note the direction is OPPOSITE to the
#   theory: AI-Human posts were rated slightly MORE credible (5.12 vs 4.87).
#
# RESULT H2 (main sample): NOT SUPPORTED.
#   a  (condition -> credibility)          b = -0.25, p = .300
#   b  (credibility -> brand attitude)     b =  1.01, p < .001
#   c' (direct effect)                     b =  0.27, p = .103
#   c  (total effect)                      b =  0.02, p = .944
#   indirect a*b = -0.25, 95% bootstrap CI [-0.78, 0.21] -> includes 0, no mediation.
#   Interpretation: credibility is a very strong driver of brand attitude
#   (each scale point of credibility ~ one point of brand attitude), but the order
#   of human/AI involvement does not move credibility, so there is nothing to
#   carry through. The a-path is the broken link.
#   (The direct and indirect effects have opposite signs and roughly cancel out,
#   which is why the total effect is ~0. Neither is significant on its own, so do
#   not over-interpret this as "inconsistent mediation".)
#
# RESULT ROBUSTNESS (task 1; manipulation check passed, N = 99): SAME CONCLUSION.
#   H1: 4.92 vs 4.96, t(96.0) = -0.12, p = .906, d = -0.02.
#   Credibility: 4.82 vs 5.19, t(96.7) = -1.43, p = .157, d = -0.29
#     (same reversed direction, slightly larger but still not significant).
#   H2: indirect = -0.38, 95% CI [-0.97, 0.12] -> includes 0, no mediation.
#   So the null results are not caused by inattentive participants who missed the label.
#
# RESULT SENSITIVITY (all complete responses, prereg. rule, N = 120): SAME CONCLUSION.
#   H1 p = .925, credibility p = .328, indirect = -0.22, CI [-0.69, 0.23].
#   The attention-check exclusion does not change anything.
#
# POWER NOTE (for the limitations section): with ~57 per group, a two-sided
#   t-test at alpha = .05 has 80% power only for d >= ~0.53. The study can rule out
#   a medium/large effect of the label, but not a small one (d ~ 0.2).
# --------------------------------------------------

# ==================================================
# 10. Exploratory moderation by attitude toward AI
# ==================================================
# Attitude toward AI was measured BEFORE the stimulus (survey flow), so it cannot
# be affected by the manipulation -> fine as a moderator.
# Moderator is mean-centred; IV coded 0/1, so the IV coefficient is the condition
# effect for someone with average AI attitude.
#   Model A: brand_attitude ~ IV * ai_c       (moderation of the main effect)
#   Model B: credibility    ~ IV * ai_c       (moderation of the a-path, as in the
#                                              original framework slide)
#   + conditional indirect effects at -1 SD / mean / +1 SD and the index of
#     moderated mediation (PROCESS model 7), bootstrapped.
header("10. Exploratory moderation by attitude toward AI (main sample)")


def moderation(d, n_boot=N_BOOT, seed=SEED):
    d = d.copy()
    d["ai_c"] = d["ai_attitude"] - d["ai_attitude"].mean()
    sd = d["ai_attitude"].std()
    res = {}
    coef_rows, slope_rows = [], []
    for name, dv in [("A: brand attitude", "brand_attitude"), ("B: credibility", "credibility")]:
        fit = smf.ols(f"{dv} ~ IV * ai_c", data=d).fit()
        fit_hc3 = smf.ols(f"{dv} ~ IV * ai_c", data=d).fit(cov_type="HC3")
        res[name] = fit
        for term in fit.params.index:
            coef_rows.append({
                "Model": name, "Term": term, "b": fit.params[term], "SE": fit.bse[term],
                "t": fit.tvalues[term], "p": fit.pvalues[term],
                "CI95_low": fit.conf_int().loc[term, 0], "CI95_high": fit.conf_int().loc[term, 1],
                "p_HC3": fit_hc3.pvalues[term], "R2": fit.rsquared, "N": int(fit.nobs),
            })
        # simple slopes: effect of IV at -1 SD, mean, +1 SD of AI attitude
        cov = fit.cov_params()
        for lab, w in [("-1 SD", -sd), ("Mean", 0.0), ("+1 SD", sd)]:
            est = fit.params["IV"] + w * fit.params["IV:ai_c"]
            se = np.sqrt(cov.loc["IV", "IV"] + w ** 2 * cov.loc["IV:ai_c", "IV:ai_c"]
                         + 2 * w * cov.loc["IV", "IV:ai_c"])
            tval = est / se
            p = 2 * stats.t.sf(abs(tval), fit.df_resid)
            tc = stats.t.ppf(0.975, fit.df_resid)
            slope_rows.append({"Model": name, "AI attitude": lab,
                               "AI attitude value": d["ai_attitude"].mean() + w,
                               "Effect of Human-AI (vs AI-Human)": est, "SE": se, "t": tval, "p": p,
                               "CI95_low": est - tc * se, "CI95_high": est + tc * se})

    # Moderated mediation (PROCESS model 7): a-path moderated, b-path not
    rng = np.random.default_rng(seed)
    iv = d["IV"].to_numpy(float); w = d["ai_c"].to_numpy(float)
    m = d["credibility"].to_numpy(float); y = d["brand_attitude"].to_numpy(float)
    n = len(d)

    def est_once(idx):
        one = np.ones(len(idx))
        a = ols_coefs(np.column_stack([one, iv[idx], w[idx], iv[idx] * w[idx]]), m[idx])
        b = ols_coefs(np.column_stack([one, m[idx], iv[idx]]), y[idx])[1]
        a1, a3 = a[1], a[3]
        return [(a1 - sd * a3) * b, a1 * b, (a1 + sd * a3) * b, a3 * b]

    point = est_once(np.arange(n))
    boot = np.array([est_once(rng.integers(0, n, n)) for _ in range(n_boot)])
    ci = np.percentile(boot, [2.5, 97.5], axis=0)
    modmed = pd.DataFrame({
        "Quantity": ["Indirect effect at -1 SD AI attitude", "Indirect effect at mean",
                     "Indirect effect at +1 SD AI attitude", "Index of moderated mediation"],
        "Estimate": point, "Boot_SE": boot.std(axis=0, ddof=1),
        "BootCI_low": ci[0], "BootCI_high": ci[1],
    })
    return pd.DataFrame(coef_rows), pd.DataFrame(slope_rows), modmed, res, d


mod_coef, mod_slopes, mod_med, mod_fits, df_mod = moderation(df)
print(f"AI attitude: M = {df['ai_attitude'].mean():.2f}, SD = {df['ai_attitude'].std():.2f}, "
      f"alpha = {alphas['ai_attitude']:.3f}")
print("AI attitude by condition (randomisation check):")
r_ai = ttest_by_condition(df, "ai_attitude")
print_ttest(r_ai)
print("\nRegression coefficients (OLS; p_HC3 = heteroscedasticity-robust):")
print(mod_coef.round(3).to_string(index=False))
print("\nSimple slopes (effect of Human-AI vs AI-Human):")
print(mod_slopes.round(3).to_string(index=False))
print(f"\nModerated mediation (PROCESS model 7), {N_BOOT} bootstrap resamples:")
print(mod_med.round(3).to_string(index=False))

# Same moderation on the robustness sample (reported in the appendix table)
mod_coef_mc, mod_slopes_mc, mod_med_mc, _, _ = moderation(df_mc)
for t in (mod_coef, mod_slopes, mod_med):
    t.insert(0, "Sample", "Main")
for t in (mod_coef_mc, mod_slopes_mc, mod_med_mc):
    t.insert(0, "Sample", "Robustness")
mod_coef_all = pd.concat([mod_coef, mod_coef_mc], ignore_index=True)
mod_slopes_all = pd.concat([mod_slopes, mod_slopes_mc], ignore_index=True)
mod_med_all = pd.concat([mod_med, mod_med_mc], ignore_index=True)
print("\nRobustness sample - interaction terms only:")
print(mod_coef_mc[mod_coef_mc["Term"] == "IV:ai_c"].round(3).to_string(index=False))
print(mod_med_mc.round(3).to_string(index=False))

# --------------------------------------------------
# RESULT MODERATION (task 2, exploratory): NO MODERATION.
#   Randomisation check: AI attitude does not differ by condition
#   (6.04 vs 6.00, p = .937), so the groups are comparable on the moderator.
#   Model A, brand attitude ~ condition x AI attitude (R2 = .345):
#     condition b = 0.01, p = .976; AI attitude b = 0.30, p < .001;
#     interaction b = 0.07, p = .431 (HC3-robust p = .495).
#   Model B, credibility ~ condition x AI attitude (R2 = .384):
#     condition b = -0.26, p = .173; AI attitude b = 0.28, p < .001;
#     interaction b = 0.02, p = .771.
#   Simple slopes: the condition effect is non-significant at -1 SD, the mean and
#     +1 SD of AI attitude in both models (all p > .17).
#   Moderated mediation (PROCESS model 7): index = 0.02, 95% CI [-0.14, 0.18]
#     -> includes 0. Robustness sample (N = 99): same, index = 0.03 [-0.15, 0.22].
#   Interpretation: people who like AI rate both the post (+0.28 per scale point)
#   and the brand (+0.30) more positively, whichever label they saw, so AI attitude
#   is a strong main-effect predictor, but it does not change how people react to
#   the ORDER of human/AI involvement. Worth reporting as a covariate-like finding
#   and as a lead for future research (e.g., AI vs no-AI label instead of order).
# --------------------------------------------------


# ==================================================
# 11. Results tables (paper-ready) and figures
# ==================================================
header("11. Results tables and figures")


def fmt_p(p):
    if pd.isna(p):
        return ""
    return "< .001" if p < .001 else f"{p:.3f}".lstrip("0")


def ms(m, s):
    return f"{m:.2f} ({s:.2f})"


# Table 1 - means (SD) by condition + reliability, main sample
t1_rows = []
for v, lab, scale in [("brand_attitude", "Brand attitude", "1-7"),
                      ("credibility", "Perceived credibility", "1-7"),
                      ("ai_attitude", "Attitude toward AI", "1-10")]:
    g = df.groupby("condition", observed=True)[v]
    t1_rows.append({
        "Variable": lab, "Scale": scale, "alpha": f"{alphas[v]:.2f}",
        "Total M (SD)": ms(df[v].mean(), df[v].std()),
        f"Human-AI M (SD), n={int((df.IV == 1).sum())}": ms(g.mean()["Human-AI"], g.std()["Human-AI"]),
        f"AI-Human M (SD), n={int((df.IV == 0).sum())}": ms(g.mean()["AI-Human"], g.std()["AI-Human"]),
    })
table1 = pd.DataFrame(t1_rows)

# Table 2 - H1 t-tests, main vs robustness vs sensitivity
table2 = pd.DataFrame({
    "Sample": ttest_tbl["Sample"], "N": ttest_tbl["N"],
    "DV": ttest_tbl["DV"].map({"brand_attitude": "Brand attitude", "credibility": "Perceived credibility"}),
    "Human-AI M (SD)": [ms(a, b) for a, b in zip(ttest_tbl.M_HumanAI, ttest_tbl.SD_HumanAI)],
    "AI-Human M (SD)": [ms(a, b) for a, b in zip(ttest_tbl.M_AIHuman, ttest_tbl.SD_AIHuman)],
    "Diff [95% CI]": [f"{d:.2f} [{l:.2f}, {h:.2f}]" for d, l, h in
                      zip(ttest_tbl.Diff, ttest_tbl.CI95_low, ttest_tbl.CI95_high)],
    "Welch t (df)": [f"{t:.2f} ({f:.1f})" for t, f in zip(ttest_tbl.t, ttest_tbl.df)],
    "p (two-sided)": ttest_tbl.p_two_sided.map(fmt_p),
    "p (one-sided)": ttest_tbl.p_one_sided.map(fmt_p),
    "Cohen's d": ttest_tbl.Cohens_d.round(2),
})

# Table 3 - mediation, main vs robustness vs sensitivity
table3 = pd.DataFrame({
    "Sample": med_tbl["Sample"], "N": med_tbl["N"], "Path": med_tbl["Path"],
    "b": med_tbl["b"].round(3), "SE": med_tbl["SE"].round(3), "p": med_tbl["p"].map(fmt_p),
    "95% bootstrap CI": [("" if pd.isna(l) else f"[{l:.3f}, {h:.3f}]")
                         for l, h in zip(med_tbl.BootCI_low, med_tbl.BootCI_high)],
})

# Table 4 - moderation (main sample)
mc = mod_coef_all[mod_coef_all["Sample"] == "Main"]
term_lab = {"Intercept": "Intercept", "IV": "Condition (Human-AI = 1)",
            "ai_c": "Attitude toward AI (centred)", "IV:ai_c": "Condition x Attitude toward AI"}
table4 = pd.DataFrame({
    "Model": mc["Model"], "Term": mc["Term"].map(term_lab),
    "b": mc["b"].round(3), "SE": mc["SE"].round(3), "t": mc["t"].round(2),
    "p": mc["p"].map(fmt_p), "95% CI": [f"[{l:.3f}, {h:.3f}]" for l, h in zip(mc.CI95_low, mc.CI95_high)],
    "R2": mc["R2"].round(3),
})

for name, tbl in [("Table 1", table1), ("Table 2", table2), ("Table 3", table3), ("Table 4", table4)]:
    print(f"\n{name}")
    print(tbl.to_string(index=False))

# ---- Figures ----
C_HA, C_AH = "#257de0", "#f47230"   # condition colours (fixed: Human-AI blue, AI-Human orange)
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
})


def mean_ci(x):
    x = np.asarray(x)
    se = x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * se


# Figure 1 - brand attitude and credibility by condition (means, 95% CI, raw data)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8), sharey=True)
rng = np.random.default_rng(1)
for ax, (v, lab) in zip(axes, [("brand_attitude", "Brand attitude"), ("credibility", "Perceived credibility")]):
    for x, (cond, col) in enumerate([("Human-AI", C_HA), ("AI-Human", C_AH)]):
        vals = df.loc[df["case"] == cond, v].to_numpy()
        jit = rng.uniform(-0.12, 0.12, len(vals))
        ax.scatter(x + jit - 0.18, vals, s=12, color=col, alpha=0.35, linewidths=0)
        m, h = mean_ci(vals)
        ax.errorbar(x + 0.12, m, yerr=h, fmt="o", color=col, ms=8, lw=2, capsize=4,
                    markeredgecolor="white", markeredgewidth=1.5)
        ax.text(x + 0.24, m, f"{m:.2f}", va="center", color=INK, fontsize=9)
    r = ttest_tbl[(ttest_tbl.Sample.str.startswith("Main")) & (ttest_tbl.DV == v)].iloc[0]
    ax.set_title(f"{lab}\nt({r['df']:.0f}) = {r['t']:.2f}, p = {fmt_p(r['p_two_sided'])}, d = {r['Cohens_d']:.2f}",
                 fontsize=10, color=INK)
    ax.set_xticks([0, 1], ["Human-AI", "AI-Human"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0.5, 7.5)
    ax.set_yticks(range(1, 8))
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
axes[0].set_ylabel("Mean score (1-7)")
fig.text(0.01, 0.01, f"Main sample, N = {len(df)}. Dots = participants; marker = mean with 95% CI.",
         fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(OUT / "Figure1_means_by_condition.png", dpi=300)
fig.savefig(OUT / "Figure1_means_by_condition.pdf")
plt.close(fig)

# Figure 2 - moderation: predicted brand attitude across attitude toward AI
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8), sharey=True)
grid = np.linspace(df["ai_attitude"].min(), df["ai_attitude"].max(), 100)
for ax, (name, v, lab) in zip(axes, [("A: brand attitude", "brand_attitude", "Brand attitude"),
                                     ("B: credibility", "credibility", "Perceived credibility")]):
    fit = mod_fits[name]
    for cond, ivv, col in [("Human-AI", 1, C_HA), ("AI-Human", 0, C_AH)]:
        sub = df_mod[df_mod["IV"] == ivv]
        ax.scatter(sub["ai_attitude"], sub[v], s=12, color=col, alpha=0.3, linewidths=0)
        nd = pd.DataFrame({"IV": ivv, "ai_c": grid - df["ai_attitude"].mean()})
        pr = fit.get_prediction(nd).summary_frame(alpha=0.05)
        ax.fill_between(grid, pr["mean_ci_lower"], pr["mean_ci_upper"], color=col, alpha=0.12, lw=0)
        ax.plot(grid, pr["mean"], color=col, lw=2, label=cond)
    row = mod_coef[(mod_coef.Model == name) & (mod_coef.Term == "IV:ai_c")].iloc[0]
    ax.set_title(f"{lab}\ninteraction b = {row['b']:.2f}, p = {fmt_p(row['p'])}", fontsize=10, color=INK)
    ax.set_xlabel("Attitude toward AI (1-10)")
    ax.set_ylim(0.5, 7.5)
    ax.set_yticks(range(1, 8))
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
axes[0].set_ylabel("Score (1-7)")
axes[0].legend(frameon=False, loc="lower right")
fig.text(0.01, 0.01, f"Main sample, N = {len(df)}. Lines = OLS predictions with 95% CI.",
         fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(OUT / "Figure2_moderation_AI_attitude.png", dpi=300)
fig.savefig(OUT / "Figure2_moderation_AI_attitude.pdf")
plt.close(fig)

# FIGURES:
#   Figure 1: the two condition means sit almost on top of each other for brand
#     attitude, with heavily overlapping 95% CIs -> visual version of the H1 null.
#     For credibility the AI-Human mean is slightly higher, but CIs overlap.
#     The individual dots show the wide spread (scores from 1 to 7 in both groups):
#     differences between people are much larger than differences between conditions.
#   Figure 2: both lines rise steeply with AI attitude and run nearly parallel ->
#     strong main effect of AI attitude, no interaction with condition.

# ==================================================
# 12. Export
# ==================================================
header("12. Export")
xlsx = OUT / "Group2_results.xlsx"
with pd.ExcelWriter(xlsx) as xw:
    table1.to_excel(xw, sheet_name="T1_Descriptives_by_cond", index=False)
    table2.to_excel(xw, sheet_name="T2_H1_ttests", index=False)
    table3.to_excel(xw, sheet_name="T3_H2_mediation", index=False)
    table4.to_excel(xw, sheet_name="T4_Moderation", index=False)
    mod_slopes_all.to_excel(xw, sheet_name="Moderation_simple_slopes", index=False)
    mod_med_all.to_excel(xw, sheet_name="Moderated_mediation", index=False)
    mod_coef_all.to_excel(xw, sheet_name="Moderation_raw", index=False)
    ttest_tbl.to_excel(xw, sheet_name="Ttests_raw", index=False)
    med_tbl.to_excel(xw, sheet_name="Mediation_raw", index=False)
    pd.DataFrame({"Scale": list(alphas), "Cronbach_alpha": list(alphas.values())}).to_excel(xw, sheet_name="Reliability", index=False)
df.to_csv(OUT / "analysis_dataset_main.csv", index=False)
df_mc.to_csv(OUT / "analysis_dataset_manipcheck.csv", index=False)
for p in sorted(OUT.iterdir()):
    print(" ", p.name)

# ==================================================
# OVERALL SUMMARY (for the results / discussion section)
# ==================================================
# 1. Manipulation check passed: ~87% identified the label they saw.
# 2. H1 not supported: the order of human/AI involvement (Human-AI vs AI-Human)
#    did not affect brand attitude (d = 0.01, p = .944).
# 3. H2 not supported: no indirect effect through credibility. Credibility strongly
#    predicts brand attitude (b ~ 1.0), but the label order does not change
#    credibility (and the non-significant trend favours AI-Human).
# 4. Robust: identical conclusions for N = 99 (manipulation check passed) and
#    N = 120 (preregistered exclusion rule only).
# 5. Exploratory: attitude toward AI strongly predicts credibility and brand
#    attitude but does not moderate the condition effect.
# Possible explanations to discuss: both labels mention AI, so participants may
#   simply register "AI was involved" and not the order; the same image was shown
#   in both conditions, so only the label text differed (subtle manipulation);
#   power is limited to medium-or-larger effects.

