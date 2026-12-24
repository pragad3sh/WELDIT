# Architecture

WeldIt is organized around a Python scene model.

- `weldit/core/` holds transforms, part designs and instances, seam data, snapping and path editing, workpiece placement, registration, and application state. Core modules avoid imports from MuJoCo and Qt where the model can remain independent.
- `weldit/sim/` builds the MJCF workcell, runs forward kinematics and inverse kinematics, checks collisions, simulates the depth camera, and plans timed trajectories.
- `weldit/app/` contains the PySide6 workflow, the PyVista viewport, scan display, scene setup and separate CAD sketch workspace.
- `config/weldit.yaml` contains the workcell, camera, torch, planner and UI defaults.
- `assets/parts/` contains small sample part meshes. `assets/paths/demo_seams.json` contains example seam data.

The simulator is the source for robot pose, collision and camera depth. The CAD sketch is stored in the part's design frame. A part instance carries the world pose, and that pose transforms its seam into the workcell.

The scene tracks simulated workpieces separately from recognized instances. Workpieces are the physical meshes placed on the table and seen by the virtual camera. Instances are the app's belief about design poses, created by Sync acceptance or manual placement. Planning and selection operate on instances, while MuJoCo collision and camera geometry use the physical workpieces.

The scan and matching flow proposes alignments. An accepted result becomes an instance in the scene. The planner then checks reachability, configured torch frames, joint motion and collisions before playback.

The default workcell uses a generated demo torch mesh. Its collision geometry and TCP/reference points are configured separately. An imported torch mesh may need its own frame and collision calibration.
