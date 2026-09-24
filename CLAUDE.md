# Repo rules

Code style follows the ponytail plugin (installed at project scope; run `/reload-plugins` if it is not active).

- Never trade away money safety to save lines: ledger invariants, spend caps, kill switch, input validation and tests stay.
- Before calling a change done: `python -m unittest` and `python -m pyflakes darwinbot tests`.
