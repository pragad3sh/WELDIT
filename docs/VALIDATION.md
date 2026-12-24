# Validation record

This record is for the staged folder on Windows 11 with Python 3.11, using the pinned Menagerie UR10e model. The quick test command completed with 39 passed and 19 deselected in 1.64 seconds. `scripts/check_workflow_ui.py` passed with `QT_QPA_PLATFORM=offscreen`.

The full test command completed with 56 passed, 1 failed and 1 expected failure in 107.76 seconds. The failing test was `tests/test_planner_a7.py::test_curved_arc_on_plate_plans_with_15_waypoints`. It stops because its approach pose is unreachable or in collision. The same test was run in the original working folder and produced the same failure. The expected failure is the retained registration-accuracy acceptance gate.

The registration evaluation is synthetic. The recorded Phase B run found 47/50 correct T-joint results at 2 mm noise and 45/50 at 5 mm. Box-hole was 49/50 at both noise levels. Wrong FOUND was zero for those groups. The A8 L-bracket baseline was 1/50 and 4/50 correct, with 0 and 1 wrong FOUND. These results do not meet the project's accuracy target for every design.

Commands used from the staged folder:

```cmd
..\.venv\Scripts\python.exe scripts\setup.py --skip-install
..\.venv\Scripts\python.exe scripts\setup.py --skip-download
..\.venv\Scripts\python.exe -m pytest -q -m "not slow"
..\.venv\Scripts\python.exe -m pytest -q
```

The staged files were tested with the workspace's existing Python 3.11 environment. The setup command downloaded the pinned UR10e model through GitHub's HTTPS API. A second setup invocation checked the pinned requirements against the installed environment. The setup command did not create a fresh virtual environment. No Git commands were run.
