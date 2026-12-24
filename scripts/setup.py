"""Install WeldIt and fetch only the UR10e Menagerie model it needs."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MENAGERIE_REPO = "google-deepmind/mujoco_menagerie"
MENAGERIE_COMMIT = "0b8773ab17a2472e819ac366cd9f73d4df352435"
MODEL_PREFIX = "universal_robots_ur10e/"
MODEL_DIR = ROOT / "assets" / "menagerie" / "universal_robots_ur10e"


def _read_json(url: str) -> dict:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "WeldIt-setup", "Accept": "application/vnd.github+json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def download_ur10e(force: bool = False) -> None:
    """Download the pinned UR10e model and its own license from Menagerie."""
    model_xml = MODEL_DIR / "ur10e.xml"
    model_license = MODEL_DIR / "LICENSE"
    existing_meshes = list((MODEL_DIR / "assets").glob("*.obj"))
    if not force and model_xml.is_file() and model_license.is_file() and len(existing_meshes) >= 20:
        print(f"UR10e Menagerie files are already present in {MODEL_DIR}")
        return

    api_url = (
        f"https://api.github.com/repos/{MENAGERIE_REPO}/git/trees/"
        f"{MENAGERIE_COMMIT}?recursive=1"
    )
    tree = _read_json(api_url)
    if tree.get("truncated"):
        raise RuntimeError("GitHub returned a truncated Menagerie file list")

    model_files = [
        item["path"]
        for item in tree.get("tree", [])
        if item.get("type") == "blob"
        and item["path"].startswith(MODEL_PREFIX)
        and (Path(item["path"]).suffix.lower() in {".xml", ".obj", ".md"}
             or Path(item["path"]).name == "LICENSE")
    ]
    if "universal_robots_ur10e/ur10e.xml" not in model_files:
        raise RuntimeError("The pinned Menagerie tree has no UR10e MJCF")
    if "universal_robots_ur10e/LICENSE" not in model_files:
        raise RuntimeError("The pinned Menagerie tree has no UR10e license file")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    base_url = f"https://raw.githubusercontent.com/{MENAGERIE_REPO}/{MENAGERIE_COMMIT}/"
    for index, relative_path in enumerate(model_files, start=1):
        relative_model_path = Path(*Path(relative_path).parts[1:])
        if relative_model_path.is_absolute() or ".." in relative_model_path.parts:
            raise RuntimeError(f"Unsafe Menagerie path returned by GitHub: {relative_path}")
        destination = MODEL_DIR / relative_model_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(
            base_url + relative_path,
            headers={"User-Agent": "WeldIt-setup"},
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            destination.write_bytes(response.read())
        print(f"Downloaded UR10e file {index}/{len(model_files)}")

    if not model_xml.is_file() or not model_license.is_file():
        raise RuntimeError("UR10e download did not produce the MJCF and license files")
    print(f"UR10e model downloaded to {MODEL_DIR}")
    print("Review the model's included LICENSE before redistributing its files.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare a local WeldIt environment")
    parser.add_argument("--skip-install", action="store_true", help="skip pip installs")
    parser.add_argument("--skip-download", action="store_true", help="keep existing UR10e files")
    parser.add_argument("--force-download", action="store_true", help="download the pinned model again")
    parser.add_argument("--with-cad", action="store_true", help="install optional STEP import support")
    args = parser.parse_args()

    if not args.skip_install:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")],
            check=True,
        )
        if args.with_cad:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements-cad.txt")],
                check=True,
            )
    if args.skip_download:
        if not (MODEL_DIR / "ur10e.xml").is_file():
            raise RuntimeError(
                f"UR10e model is missing from {MODEL_DIR}; run setup without --skip-download"
            )
    else:
        download_ur10e(force=args.force_download)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
