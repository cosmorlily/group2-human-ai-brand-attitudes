# How the Order of Human-AI Collaboration Shapes Brand Attitudes on Social Media

**Group 2 data analysis: robustness check, moderation, results tables and figures**

This repo holds the Python version of our analysis (`Group2DataAnalysis_v2.Rmd`, sections 1–9) plus the three open tasks:

1. **Robustness check:** H1 and H2 rerun on the N = 99 sample that passed the manipulation check
2. **Section 10:** exploratory moderation by attitude toward AI
3. **Sections 11–12:** results tables and figures for the paper

Section 7 (descriptives) is left for Selin. The script has an empty placeholder for it.

> **Please review before Wednesday:** the numbers below, the interpretation comments in `group2_analysis.py`, and the open questions at the end.

---

## TL;DR

| | Result |
|---|---|
| Manipulation check | ✅ Worked. 87% picked the label they saw (Fisher's exact test, p < .001) |
| **H1** Human-AI → more positive brand attitude | ❌ **Not supported.** 5.01 vs 4.99, p = .944, d = 0.01 |
| **H2** Mediation through credibility | ❌ **Not supported.** Indirect effect = −0.25, 95% CI [−0.78, 0.21] |
| Robustness (N = 99) | Same conclusions |
| Sensitivity (N = 120, preregistered rule only) | Same conclusions |
| Moderation by attitude toward AI | ❌ No interaction (p = .431). AI attitude has a strong main effect (b = 0.30, p < .001) |

**In one sentence:** credibility strongly drives brand attitude, but whether the label says "human first, then AI" or "AI first, then human" changes neither credibility nor brand attitude.

---

## Sample

| Step | N | AI-Human | Human-AI |
|---|---|---|---|
| Complete responses (preregistered rule) | 120 | 60 | 60 |
| + passed attention check (**main sample**) | **114** | 59 | 55 |
| + passed manipulation check (**robustness sample**) | **99** | 52 | 47 |

The attention-check exclusion was **not preregistered**. The preregistration only excludes incomplete responses, so we also report N = 120 as a sensitivity check.

## Reliability

| Scale | Items | Range | Cronbach's α |
|---|---|---|---|
| Brand attitude (Spears & Singh 2004) | 5 | 1–7 | .983 |
| Perceived credibility (Appelman & Sundar 2016) | 3 | 1–7 | .902 |
| Attitude toward AI (Grassini 2023) | 4 | 1–10 | .957 |

## Manipulation check

| Condition | Answer 1: "AI generated, human edited" | 2: "human, no AI" | 4: "human created, AI refined" | 5: "don't remember" | Passed |
|---|---|---|---|---|---|
| AI-Human (n = 59) | **52** | 1 | 3 | 3 | 88% |
| Human-AI (n = 55) | 3 | 0 | **47** | 5 | 85% |

Answers depend strongly on condition (Fisher's exact test on the 2 × 4 condition × answer table, p < .001), so participants noticed the label. Pass rates are similar in both groups, so dropping the 15 who failed keeps the groups balanced.

- **Why Fisher:** 4 of the 8 cells have expected counts below 5 (e.g. only 1 person chose "human, no AI"). The chi-square approximation is unreliable in that case, and Fisher's exact test is not. This is the same test as `fisher.test()` in the Rmd.
- **Chi-square as cross-check only:** χ²(3) = 83.84, p < .001, same conclusion. The 3 degrees of freedom come from the full answer table: (2 conditions − 1) × (4 answer options − 1) = 3. The 88% / 85% are pass rates per condition, a summary of that table, not the table the test uses.

---

## Table 1: Means (SD) by condition, main sample (N = 114)

| Variable | Total | Human-AI (n = 55) | AI-Human (n = 59) |
|---|---|---|---|
| Brand attitude (1–7) | 5.00 (1.56) | 5.01 (1.54) | 4.99 (1.60) |
| Perceived credibility (1–7) | 5.00 (1.29) | 4.87 (1.24) | 5.12 (1.33) |
| Attitude toward AI (1–10) | 6.02 (2.73) | 6.04 (2.74) | 6.00 (2.75) |

## Table 2: H1 and the preregistered credibility t-test (Welch)

Difference = Human-AI − AI-Human.

| Sample | DV | Diff [95% CI] | t (df) | p two-sided | p one-sided | d |
|---|---|---|---|---|---|---|
| **Main (114)** | Brand attitude | 0.02 [−0.56, 0.60] | 0.07 (111.9) | .944 | .472 | 0.01 |
| | Credibility | −0.25 [−0.73, 0.23] | −1.04 (112.0) | .299 | .851 | −0.20 |
| **Robustness (99)** | Brand attitude | −0.04 [−0.68, 0.60] | −0.12 (96.0) | .906 | .547 | −0.02 |
| | Credibility | −0.38 [−0.90, 0.15] | −1.43 (96.7) | .157 | .922 | −0.29 |
| Sensitivity (120) | Brand attitude | −0.03 [−0.59, 0.53] | −0.09 (117.4) | .925 | .537 | −0.02 |
| | Credibility | −0.23 [−0.69, 0.23] | −0.98 (117.0) | .328 | .836 | −0.18 |

Levene's tests are all p > .25, so the variances are equal. Welch and Student t give the same conclusions.

## Table 3: H2 mediation (IV → credibility → brand attitude, 5,000 bootstrap resamples)

IV coded Human-AI = 1, AI-Human = 0.

| Path | Main (114) | Robustness (99) | Sensitivity (120) |
|---|---|---|---|
| a: IV → credibility | −0.25, p = .300 | −0.38, p = .158 | −0.23, p = .328 |
| b: credibility → brand attitude | **1.01, p < .001** | **1.02, p < .001** | **0.98, p < .001** |
| c′: direct effect | 0.27, p = .103 | 0.34, p = .061 | 0.20, p = .253 |
| c: total effect | 0.02, p = .944 | −0.04, p = .906 | −0.03, p = .925 |
| **a×b: indirect [95% CI]** | **−0.25 [−0.78, 0.21]** | **−0.38 [−0.97, 0.12]** | **−0.22 [−0.69, 0.23]** |

All indirect-effect CIs include 0, so there is no mediation.

## Table 4: Exploratory moderation by attitude toward AI (main sample)

AI attitude is mean-centred.

| Term | Model A: brand attitude | Model B: credibility |
|---|---|---|
| Condition (Human-AI = 1) | 0.01, p = .976 | −0.26, p = .173 |
| Attitude toward AI | **0.30, p < .001** | **0.28, p < .001** |
| Condition × AI attitude | 0.07, p = .431 | 0.02, p = .771 |
| R² | .345 | .384 |

- **Simple slopes:** the condition effect is non-significant at −1 SD, the mean and +1 SD of AI attitude (all p > .17).
- **Moderated mediation (PROCESS model 7):** index = 0.02, 95% CI [−0.14, 0.18].
- **Robustness sample (N = 99):** same pattern, index = 0.03 [−0.15, 0.22].

---

## Figures

**Figure 1.** Brand attitude and credibility by condition. Dots are participants; markers are means with 95% CIs.

![Figure 1](output/Figure1_means_by_condition.png)

**Figure 2.** Moderation by attitude toward AI. Lines are OLS predictions with 95% CIs.

![Figure 2](output/Figure2_moderation_AI_attitude.png)

PDF versions for the paper are in `output/`.

---

## Conclusions

1. **The manipulation worked.** Participants noticed and remembered which label they saw.
2. **H1 is not supported.** The order of human and AI involvement did not affect brand attitude. The effect is practically zero (d = 0.01). Its CI rules out differences larger than about half a scale point.
3. **H2 is not supported.**
   - Perceived credibility is a very strong predictor of brand attitude (b ≈ 1.0).
   - The label order does not change credibility, so the IV → mediator path is the broken link.
   - The non-significant trend runs *against* our theory: AI-Human posts were rated slightly **more** credible.
4. **The results are robust.** The conclusions are identical with only manipulation-check passers (N = 99) and with the preregistered exclusion rule only (N = 120).
5. **Exploratory result:** people with a more positive attitude toward AI rate both the post and the brand higher, regardless of condition. AI attitude does not moderate the effect of label order.

### Possible explanations (for the discussion)

- **Both labels mention AI.** Participants may register "AI was involved" without processing the order. A human-only vs. AI-involved contrast might show a difference.
- **The manipulation was subtle.** The same post image was shown in both conditions, and only the label text differed.
- **Power is limited.** With about 57 per group, we had 80% power only for d ≥ 0.53. We can rule out medium or large effects, but not small ones (d ≈ 0.2).

---

## Open questions for Wednesday

- [ ] **One- or two-sided p for H1?** The preregistration is directional, but the data point the other way for credibility. Two-sided is safer. Both are reported.
- [ ] **Do we include the moderation in the paper?** It was preregistered as exploratory, so we could report it in a short paragraph.
- [ ] **Method differences from the R version:**
  - The mediation path p-values come from OLS. lavaan uses bootstrap standard errors, so its p-values may differ slightly. Point estimates and the bootstrap CI for the indirect effect follow the same logic.
  - Fisher's exact test: scipy only does 2×2 tables, so the script computes the 2×4 version itself. It gives the same p-value as R's `fisher.test()`.

---

## How to run

```bash
pip install -r requirements.txt
python group2_analysis.py
```

The run takes about 30 seconds. The bootstrap is seeded (20261017), so results are identical on every run.

## Repo contents

```
group2_analysis.py                 full analysis, results and interpretation as comments per section
data/
  CleanedVersion_deidentified.csv  CleanedVersion.csv without participantId / ResponseId
output/
  Group2_results.xlsx              Tables 1-4 + unrounded results (one sheet each)
  Figure1_means_by_condition.png/.pdf
  Figure2_moderation_AI_attitude.png/.pdf
  analysis_dataset_main.csv        cleaned main sample with composites (N = 114)
  analysis_dataset_manipcheck.csv  robustness sample (N = 99)
output_log.txt                     full console output of the last run
requirements.txt
```

**Data privacy:** CloudResearch participant IDs and Qualtrics response IDs were removed before upload, in line with our consent form ("reported only in aggregated form"). The original file stays local, and `.gitignore` blocks it from being committed. **Keep this repo private.**
