# Recall Radar

**What do 144,392 US owner complaints say is wrong with 24 popular cars?** Recall Radar groups complaints by the problem
they describe, finds the problems each car gets far more often than other makes, and lets you search them by meaning.

**Live site:** https://bm-shreyas05.github.io/recall-radar/

It surfaces patterns such as cracking windshields on the Subaru Outback (1,270 complaints, 17 expected), windshield trim
flying off the Ford Explorer (915, 8 expected) and headrests deploying by themselves in the Jeep Grand Cherokee (867, 4 expected).
An unusual count is a pattern in unverified complaints, not proof of a defect.

## How it works
| Step | What happens | Where |
|---|---|---|
| Collect | Complaints and recalls from the public NHTSA API | `pilot/fetch.py` |
| Group | Meaning vectors from a small local model, clustered, near-duplicates joined | `radar/embed.py`, `explorer/build.py` |
| Model | SQLite star schema and SQL marts: observed against expected, by model year | [`explorer/sql`](explorer/sql) |
| Rank | Gamma-Poisson shrinkage, ranked by a cautious lower bound so small counts cannot top the list | `explorer/build.py` |
| Write | A local 3B model names groups and drafts summaries; unsupported sentences are removed | `explorer/ai.py` |
| Search | The same model runs in your browser over 12,000 complaints | `site/app.js` |

"Expected" is how many complaints a car would have about a problem if it got it as often as other makes of the same model year.

## How accurate it is
- **Grouping:** owners pick a car part when they file, and the grouping never sees it. The group's usual part matched
  the owner's choice **78%** of the time, against 26% for always guessing "engine".
- **Summaries:** each sentence must cite real complaints, use only numbers found in them, and be close to them in meaning.
  25 of 180 sentences failed and were removed. This does not catch every mistake.
- **Names:** Claude, an AI assistant, reviewed the small model's 120 group names, changed 43 and hid 20 groups that were mixed or not about
  a fault. Every change is in [`review.json`](explorer/review.json).
- **Human check:** not done yet. `python -m explorer.accuracy page` makes a page for labelling 200 complaints, 40 of them deliberately mismatched.

## The idea that failed: predicting recalls
The project began as an early-warning system. It scored 2.23x better than chance on the data used to build it, then
**1.41x (95% CI 0.56-2.42)** on later recalls it had never been scored on. The target was 2x, so I dropped it.

### How the test worked
1. Pull complaints and recalls from the public NHTSA API.
2. Turn each complaint into a meaning vector with a small sentence model that runs locally (`all-MiniLM-L6-v2`).
3. Cluster 32,248 complaints filed up to 2018 into 200 specific defect groups, without seeing recall text.
4. Alert when a car gets far more of one defect than other makes do, and it is rising.
5. Score alerts against recalls received in the following year.

### How it was kept honest
- **Rules first.** Pass marks and the test period were written before results, and settings were
  [committed](docs/gate2_protocol.md) before the final test, which the code will only run once.
- **Swap test.** Give each recall to the wrong car and the advantage should vanish. This exposed a learned ranking that
  scored 2.7x but still got about 2.5x on wrong cars: it had learned which *defects* get recalled, not which *cars* had them.
- **Leak removal.** Complaints that mention a recall, lawsuit or bulletin are excluded, and only first recalls count.

| Stage | Lift over chance | Outcome |
|---|---|---|
| [Counting complaints](docs/pilot_results.md) | 1.52x, or 1.37x (CI 0.88-1.82) without earlier recalls | Misleading pass |
| [Word matching](docs/gate2_development.md) | 1.92x at best | Below target |
| [Learned ranking](docs/gate2_development.md) | 2.7x, about 2.5x on wrong cars | False result, rejected |
| Meaning vectors, development | 2.23x (1.07x on wrong cars) | Passed, went to final test |
| [**Meaning vectors, final test**](docs/final_result.md) | **1.41x** (1.36x on wrong cars) | **Failed** |

## Run it
Python 3.12. No GPU or API key needed.

    pip install -r requirements.txt
    python -m pytest
    python pilot/fetch.py                # about 4 minutes
    hf download sentence-transformers/all-MiniLM-L6-v2 --local-dir data/models/all-MiniLM-L6-v2 --include "*.json" "*.txt" "model.safetensors"
    python -m explorer.build             # database (first run also builds vectors, 45 minutes or so on a laptop)
    python -m explorer.ai names          # uses the saved AI text; Ollama with llama3.2:3b is needed only for new text
    python -m explorer.export            # website data
    python -m http.server --directory site

To repeat the failed recall test:

    python -m radar.tune2 200            # also 60 and 120; first run builds vectors (about 6 minutes on a laptop)
    python -m radar.tune2                # pick settings, swap test
    python -m radar.final --rehearse     # final-test code on development data

`pilot/fetch.py` downloads today's data, so numbers will drift slightly from those reported here.

## Limits
Complaints are unverified, and an alert is not proof of a defect. US data, 24 popular models, 2012-2019 model years.
Built with help from Claude Code.
