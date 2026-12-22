"""Print recall-to-defect-group links for reading. Shows no lift, so linking cannot be tuned to it."""
import sys
import numpy as np
from radar import data as D, embed
from radar.meaning import Groups, Space

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    c = D.complaints(D.DEV_END); r = D.recalls(D.DEV_END); one = r[r["first"]].drop_duplicates("campaign")
    sp = Space().fit(c.text.tolist(), r.summary.tolist())
    for k in (60, 120, 200):
        top = np.sort(np.bincount(Groups(sp, k, 0).link(sp.R).ravel(), minlength=k))[::-1]
        print(f"K {k}: busiest 10% of groups take {top[:k//10].sum()/top.sum():.0%} of links; groups never linked {np.mean(top==0):.0%}")
    g = Groups(sp, 120, 0); s = one.sample(25, random_state=5); L = g.link(sp.recalls(s.summary.tolist()))
    for q, gs in zip(s.itertuples(), L):
        print(f"\nR [{q.part}] {embed.tidy(q.summary)[:170]}")
        for x in gs: print(f"   {x:3} n={g.size[x]:4} {embed.tidy(g.example(x, c.text.tolist()))[:120]}")
