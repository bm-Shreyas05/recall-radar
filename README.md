# Recall Radar
Can driver complaints reveal a car defect before the official recall?
Status: pilot done; defect grouping in development, not yet passing its gate.

- Pilot: [results](docs/pilot_results.md), [rules](docs/pilot_protocol.md)
- Defect grouping: [development log](docs/gate2_development.md), [rules](docs/gate2_protocol.md)

    pip install numpy pandas scipy scikit-learn pytest
    python pilot/fetch.py          # about 4 minutes, cached in data/
    python pilot/replay.py         # counting baseline
    python pilot/checks.py echo    # remove earlier-recall effects
    python pilot/checks.py strict  # text signal (also strict30, strict90, strict180)
    python -m radar.tune           # defect groups, data up to 2018 only
    python -m radar.falsify 120    # shuffle test
    python -m pytest pilot tests

An alert is a pattern in unverified complaints, not proof of a defect. Data: US NHTSA public API.
