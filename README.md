# WeldIt

WeldIt is a Windows desktop prototype for drawing and checking weld paths on parts in a simulated UR10e workcell. It uses MuJoCo for the robot, collision checks and virtual RGB-D camera, with a PySide6 and PyVista interface for the workcell and CAD sketch.

## See it

Click either preview to open its short recording.

The recordings show the development workcell with a detailed torch model whose source and redistribution terms are unverified. The runnable bundle uses a simplified torch proxy. See [third-party notices](THIRD_PARTY_NOTICES.md) before publishing the recordings.

[![CAD sketch workspace](assets/screenshots/cad-sketch-window.png)](assets/videos/cad-sketch-demo.mp4)

[![MuJoCo workcell](assets/screenshots/workcell-overview.png)](assets/videos/workcell-demo.mp4)

![Torch positioned at the demo seam](assets/screenshots/torch-at-seam.png)

## What it does

- Set up a simulated table with one or more copies of a part.
- Import a part mesh, draw surface-constrained weld seams in the separate CAD sketch window, and save the path with the design.
- Capture a virtual depth scan, compare the scan with the uploaded model, and review candidate alignments.
- Plan and play a simulated robot path with configurable torch orientation, standoff and collision checks.

The regular launch starts at table setup. The main workflow is **RGB-D scan → Part and seam → Sync → Plan and playback**. A scan candidate must be reviewed and accepted before it becomes a weldable instance.

## Install

Tested on Windows 11 with Python 3.11. The setup script installs the Python requirements and downloads only the UR10e folder from MuJoCo Menagerie. The robot model is kept outside the source bundle in `assets/menagerie/`.

From Command Prompt at the project folder:

```cmd
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe scripts\setup.py
```

The simulator needs an internet connection during setup to fetch the UR10e model. The full Menagerie repository is not downloaded.

## Run

```cmd
.venv\Scripts\python.exe scripts\run_app.py
```

Optional demo starts:

```cmd
.venv\Scripts\python.exe scripts\run_app.py --drawing-demo
.venv\Scripts\python.exe scripts\run_app.py --demo
```

The app is a simulation. It does not connect to a physical robot, produce a weld bead, or model heat and material behavior. Weld parameters are configurable defaults, not certified procedures.

## Tests

```cmd
.venv\Scripts\python.exe -m pytest -q -m "not slow"
.venv\Scripts\python.exe -m pytest -q
```

The full suite includes a retained expected-failure test for registration accuracy. See [known limitations](docs/LIMITATIONS.md) for the current scope and open items.

## Optional STEP import

STEP conversion needs the optional OpenCascade package:

```cmd
.venv\Scripts\python.exe -m pip install -r requirements-cad.txt
.venv\Scripts\python.exe scripts\import_step_torch.py path\to\your_torch.step
```

The included torch is a simple demo proxy. The imported STEP file is not included in this repository. Review its license and calibrate the torch points in `config/weldit.yaml` before using it in a simulation.

## Project notes

- [Architecture](docs/ARCHITECTURE.md)
- [Known limitations](docs/LIMITATIONS.md)
- [Third-party notices](THIRD_PARTY_NOTICES.md)
- [Pre-publication checklist](docs/PUBLISHING_CHECKLIST.md)

## License

The project code and included sample assets are offered under the MIT License. The UR10e model is downloaded separately and retains its own license. See [third-party notices](THIRD_PARTY_NOTICES.md).
