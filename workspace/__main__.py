"""Start the workspace: `python -m workspace` and the browser opens on it."""

import argparse
import threading
import webbrowser
from pathlib import Path

import uvicorn

from workspace.app import create_app
from workspace.blender import DEFAULT_INSTALL_DIR, BlenderInstall
from workspace.diffusion import DiffusionInstall
from workspace.store import OldDataError


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic Data Workspace")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data",
                        help="where runs, images and settings are kept (default: ./data)")
    parser.add_argument("--blender-dir", type=Path, default=DEFAULT_INSTALL_DIR,
                        help="where Blender is, or will be set up (default: ~/blender)")
    parser.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    args = parser.parse_args()

    try:
        app = create_app(args.data_dir, blender=BlenderInstall(args.blender_dir), diffusion=DiffusionInstall())
    except OldDataError as error:
        raise SystemExit(str(error))
    url = f"http://127.0.0.1:{args.port}"
    print(f"Synthetic Data Workspace: {url}   (data in {args.data_dir})")
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
