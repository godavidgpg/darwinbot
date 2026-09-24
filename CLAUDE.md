# Coding rules for this repo (ponytail)

Before writing code, walk this ladder and stop at the first "yes":
1. Does it need to exist? 2. Already in this codebase? 3. Standard library? 4. Native platform feature?
5. Installed dependency? 6. One-liner? 7. Only then: the minimal implementation.

- One way to do a thing: remove or merge duplicate paths and modes instead of keeping both.
- Never trade away money safety to save lines: ledger invariants, spend caps, kill switch, input
  validation and tests stay.
- Run `python -m unittest` and `python -m pyflakes darwinbot tests` before calling a change done.
