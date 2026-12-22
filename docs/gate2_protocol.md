# Gate 2 protocol (written before any gate 2 result)

**Question:** can grouping complaints by specific defect, without seeing recall text, raise
alerts that beat chance by at least 2x on later recalls?

**Known beforehand:** the pilot already looked at all years with cruder methods, so the later
period is unseen by *this* method, not by us. No setting may be changed after the final run.

## Split by date
- **Development:** complaints filed and recalls received up to 2018-12-31. Alerts up to Dec 2017,
  so each has a full year of follow-up. All tuning happens here.
- **Final test:** alerts from Jan 2019 to Nov 2025, recalls up to 22 Dec 2026. Run once.
- Vocabulary and defect groups are learned only from complaints filed up to 2018-12-31.

## Method
1. Drop complaints that mention a recall, campaign, bulletin, lawsuit or NHTSA. Remove vehicle names.
2. Word weights (TF-IDF), compressed (SVD), clustered (k-means) into K defect groups.
3. Unit: model line x defect group, by month filed. Trailing window W months.
4. Expected count = complaints for that line x that group's share among *other* makes in the same window.
   Hyundai and Kia count as one make.
5. Alert when count >= 5 and Poisson P < threshold. Optional: also rising against the previous window.
   Silent for 12 months afterwards.

## Scoring
- A recall (summary + component text) is linked to its 3 nearest defect groups. Used for scoring only.
- **First recalls only:** skip a recall if its text says previously repaired/recalled or expanded, or an
  earlier recall hit the same part group on any same vehicle.
- A unit stops being eligible, for alerts and for chance draws, once any recall linked to it has been received.
- **Hit:** a first recall linked to the unit arrives 1-365 days after the alert month ends.
- **Chance:** same month, random eligible unit drawn in proportion to its recent complaints.
- **Stricter secondary comparison:** the same, but only within the same model line.
- 95% CI resamples whole model lines.

## Tuning grid (development only)
K 60/120/200; W 6/12; P 1e-3/1e-4/1e-6; rising yes/no. Pick the highest development lift among
settings with at least 40 alerts. Ties go to more alerts.

## Decision
**Pass:** final-test lift >= 2.0 over chance and 95% CI lower bound > 1. Anything else is a fail.

## Amendment 1 (22 Dec 2026, before any final-test run)
Development showed that lift over volume-matched chance can be earned by predicting popular recall
categories (see gate2_development.md). Passing now **also** requires:
- lift with real recalls above the 95th percentile of at least 200 runs with recalls shuffled between
  model lines within the same year;
- no recall-history inputs to the ranking.

## Amendment 2 (22 Dec 2026, before any result with the language model)
- Vectors now come from `all-MiniLM-L6-v2` (local, frozen) in place of TF-IDF + SVD.
- Complaint and recall vectors are each centred on their own development-period mean, because the two are
  written in different styles. A recall is linked through its 50 most similar development complaints: the 3 defect
  groups holding the most similarity-weighted neighbours, relative to each group's size.
- The linking rule is judged only by reading links and by how evenly links spread, never by lift.
- Same grid. Settings are chosen by mean lift over 4 clustering seeds, not one lucky run, with at least 40 alerts.
- No learned ranking. The final test uses the chosen settings with the same 4 seeds, and the mean is what counts.
- The final test runs only if development mean lift is >= 1.7 and beats the 95th percentile of shuffled recalls.
  Otherwise gate 2 fails without spending it.

## Freeze (22 Dec 2026, committed before the final test)
Development: 2.23x mean lift, 95% CI 1.31-3.33; shuffled recalls 1.07x, 95th percentile 1.58. This clears
Amendment 2's bar, so the final test may run once with `config.json`. `radar/final.py` refuses a second run.
Shuffles raised from 200 to 2,000 for a steadier threshold. Also to be reported whatever happens: the share of
first recalls caught (5.8% in development) and same-line lift (1.75x in development).
