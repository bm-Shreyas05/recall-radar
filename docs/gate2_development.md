# Gate 2 development log (data up to 2018 only)

**This page covers the word-matching stage, which did not pass.** The later switch to meaning vectors reached 2.23x in
development and then [failed the final test](final_result.md).

| Method (development data) | Lift over chance | Verdict |
|---|---|---|
| Unusual-count rule, best of 36 settings | 1.92x (CI 1.01-2.98) | Below 2x, and flattered by picking the best |
| Same rule, averaged over 4 seeds, 2015-2017 alerts | 1.3x-1.8x | Weak |
| Learned ranking (logistic, top 4 a month) | 2.7x-2.8x | **False result, see below** |

## The false result
The ranking leaned on "has this kind of defect been recalled before?". To test it, each recall was given to
a random other car from the same year. A real detector should drop to about 1x.

| Ranking inputs (K = 120) | Real recalls | Shuffled recalls |
|---|---|---|
| All | 2.71x | 2.56x |
| Recall history only | 3.33x | 3.11x |
| Complaint signals only | 1.46x | 0.97x |

So it had learned which defect groups attract recall links in general, not which car has a problem.
K = 200 shows the same. Complaint signals alone do drop to about 1x, but their real lift is small.

## Likely cause
Word matching. Drivers write "hood flew up"; recalls say "secondary latch may not engage". The busiest 10% of
groups take 41-53% of all recall links, so recalls are often tied to a vague group, not the right defect.
This is a hypothesis: a model that compares meaning is the way to test it.
