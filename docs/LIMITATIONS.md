# Known limitations

- WeldIt is a simulation prototype. It has no hardware connection, welding process model, heat model, or bead generation.
- Registration accuracy is not at the original acceptance target for every part and noise level. Review ambiguous and symmetric candidates manually. The full test suite retains an expected-failure regression for this open gate.
- Foreground clutter can fragment a scanned part or hide it. In those cases the matcher can return no usable candidate and manual placement is needed.
- A seam that lies on a mesh can still be unreachable or collide with the simulated workcell. A passing plan is required before playback.
- The planner uses geometric and kinematic checks. It does not model robot dynamics, controller tracking, welding speed control on real hardware, or thermal effects.
- The bundled torch is a simplified visual proxy. Its collision shapes and TCP, nozzle and contact-tip positions are configurable approximations.
- STEP import is optional and depends on OpenCascade. Users should confirm licensing for imported models and calibrate their coordinate frames.
- The default layout is tuned around the included table and UR10e. Other robots, tables, fixtures and part sizes may need new reachability and collision checks.
- Windows 11 with Python 3.11 is the tested environment. Other operating systems have not been verified in this bundle.
