# Final test: failed

Run once on 23 Dec 2026 with the settings frozen in commit `dec1a8d`. Raw numbers: [final_test.json](final_test.json).

| | Development (alerts 2012-2017) | Final test (alerts 2019-Nov 2025) | Needed |
|---|---|---|---|
| Lift over chance | 2.23x | **1.41x** | 2.0x |
| 95% CI | 1.31-3.33 | **0.56-2.42** | above 1 |
| Recalls given to the wrong cars, mean / 95th percentile | 1.07x / 1.58x | 1.36x / 2.10x | real lift above the 95th |
| Alerts followed by a matching first recall | 7.0% | **1.8%** (about 6 of 316) | - |
| First recalls caught | 5.8% | 9.5% of 50 | - |

Averages over 4 clustering seeds.

**Conclusion:** this method is not a usable recall early-warning system. About 98% of its alerts were not followed
by a matching first recall within a year, and the result cannot be told apart from chance.

## What it does and does not show
- It does **not** prove complaints carry no early signal. Only 50 first recalls fell in the test window, so the
  estimate is wide. Development data and the pilot's text check both pointed to some signal.
- Development results were probably flattered by choosing the best of 36 settings.
- The cars are 2012-2019 models, so by 2019 many had already had their first recall for a given part. The test asks a harder question
  of older cars than development did. This is a possible reason, not a tested one.
- "Matching" is decided by the language model, not by people. Some links are wrong.
- A false alert here means "no matching recall followed", not "no defect exists".

No settings were changed after this run. Any new method needs new data, such as other models or future recalls.
