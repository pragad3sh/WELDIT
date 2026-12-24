"""Launch WeldIt empty, with one drawing fixture, or with the legacy four-part demo."""
import argparse
import sys
from pathlib import Path

import yaml
from PySide6.QtWidgets import QApplication

from weldit.core.app_state import AppState
from .demo_scene import make_demo_scene, make_single_part_scene
from .startup_setup import WorkcellSetupDialog
from .window import create_window


def main(argv=None):
    parser = argparse.ArgumentParser(description="WeldIt simulated welding workcell")
    parser.add_argument("--demo", action="store_true",
                        help="start with the legacy three T-joints and one L-bracket")
    parser.add_argument("--drawing-demo", action="store_true",
                        help="start with one T-joint workpiece and its matched instance")
    args = parser.parse_args(argv)
    if args.demo and args.drawing_demo:
        parser.error("--demo and --drawing-demo cannot be used together")
    app=QApplication.instance() or QApplication([sys.argv[0]])
    if args.demo:
        state = AppState(scene=make_demo_scene())
    elif args.drawing_demo:
        state = AppState(scene=make_single_part_scene())
    else:
        config_path = Path(__file__).resolve().parents[2] / "config" / "weldit.yaml"
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        setup = WorkcellSetupDialog(cfg)
        if setup.exec() != WorkcellSetupDialog.DialogCode.Accepted or setup.scene is None:
            return 0
        state = AppState(scene=setup.scene)
    window=create_window(state)
    window.show()
    return app.exec()


if __name__=="__main__":
    raise SystemExit(main())
