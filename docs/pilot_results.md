# Pilot results (22 Dec 2026)

**Verdict: conditional go.** Counting complaints is not good enough. Reading them looks promising,
but we have only shown that the signal exists, not that a tool can find it unaided.

Data: 192 vehicles (24 model lines, 2012-2019), 144,392 complaints, 1,075 vehicle-recall rows.

## 1. Simple counting: a technical pass that does not hold up
| Measure | Result | Pre-set bar |
|---|---|---|
| Alerts followed by a recall within a year | 9.9% (118 of 1,194) | - |
| Lift over random month / volume-matched chance | 1.52x / 1.51x | 1.5x |
| Recalls caught | 15.2% (random timing: 8.6%) | 15% |

It clears the bar by a hair. After removing alerts that follow an earlier recall of the same part,
precision is 7.3% against 5.3% by chance: lift 1.37, 95% CI 0.88-1.82, which includes no effect.

## 2. Complaint text: a real signal
Do complaints filed before a recall resemble that recall more than complaints about other makes do?
This excludes complaints mentioning recalls, bulletins or lawsuits, and excludes repeat recalls.

| Complaints filed at least | Recalls tested | Matched (5% expected by chance) |
|---|---|---|
| 0 days before | 217 | 24.9% |
| 30 days before | 209 | 25.8% |
| 90 days before | 187 | 24.1% |
| 180 days before | 149 | 24.8% |

## Limits
- Section 2 uses the recall's own wording to search. A live tool will not have that.
- Matching is crude word overlap. Reading samples shows some matches are wrong.
- Some model quirks (not defects) may match because the comparison is with other makes.
- The checks in `checks.py` were designed after seeing the main result.
- Two definitions were fixed in code, not in the protocol: "eligible" recalls are at least 90 days after
  the vehicle's first complaint, and the volume-matched draw uses the same month as the alert.
- Several model years can share one recall, so the simulation p-values are optimistic; the CI resamples model lines.

## Next gate
Group complaints by specific defect, without seeing recall text, and replay on recalls held out by date.
**Continue only if** lift over volume-matched chance is at least 2x with a CI above 1, on first recalls only.
