# Contributing

Bug reports and focused changes are welcome. Include the Windows and Python versions, the command you ran, and the complete error message when reporting a problem.

Before opening a change, run the quick tests:

```cmd
.venv\Scripts\python.exe -m pytest -q -m "not slow"
```

Keep tunable workcell and planner settings in `config/weldit.yaml`. Do not add downloaded robot models, uploaded customer CAD, or generated caches to the source tree.
