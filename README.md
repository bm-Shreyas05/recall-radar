# Recall Radar

**Can car owners' complaints reveal a dangerous defect before the official recall?**

I tested this on 144,392 US complaints about 24 car models, replaying history month by month so the system only ever
saw what was known at the time. **The honest answer: not with this method.** It scored 2.23x better than chance on the
data used to build it, then 1.41x (95% CI 0.56-2.42) on later recalls it had never been scored on. The target was 2x.

## How it works
1. Pull complaints and recalls from the public NHTSA API.
2. Turn each complaint into a meaning vector with a small sentence model that runs locally (`all-MiniLM-L6-v2`).
3. Cluster 32,248 complaints filed up to 2018 into 200 specific defect groups, without seeing recall text.
4. Alert when a car gets far more of one defect than other makes do, and it is rising.
5. Score alerts against recalls received in the following year.

## How it was kept honest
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
    python -m radar.tune2 200            # also 60 and 120; first run builds vectors (about 6 minutes on a laptop)
    python -m radar.tune2                # pick settings, swap test
    python -m radar.final --rehearse     # final-test code on development data

`pilot/fetch.py` downloads today's data, so numbers will drift slightly from those reported here.

## Limits
Complaints are unverified, and an alert is not proof of a defect. US data, 24 popular models, 2012-2019 model years.
Built with help from Claude Code.
