"""Blender: finding it and setting it up (BlenderInstall). The Generator (generator.py) runs it.

Setting up on macOS needs one extra step. macOS protects an app bundle from
changes once it has been launched, but BlenderProc installs its Python packages
inside Blender.app on the first run. So before Blender's first launch, setup
links that package folder to a folder next to it (<install dir>/custom-python-packages).
"""

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.request
from collections import deque
from pathlib import Path

WORKER = Path(__file__).with_name("blender_worker.py")
DEFAULT_INSTALL_DIR = Path("~/blender").expanduser()
BLENDER_VERSION = "4.2.1"  # the version BlenderProc 2.8 uses
MAC_FOLDER = f"blender-{BLENDER_VERSION}-macos-arm64"
MAC_DOWNLOAD = f"https://download.blender.org/release/Blender4.2/{MAC_FOLDER}.dmg"
PACKAGES_DONE = "installed_packages_cache_v2.json"


def find_launcher() -> str | None:
    """The `blenderproc` command: $BLENDERPROC, this Python's environment, the PATH, or a base Anaconda install."""
    candidates = [os.environ.get("BLENDERPROC"), str(Path(sys.prefix) / "bin" / "blenderproc"),
                  shutil.which("blenderproc"), "/opt/anaconda3/bin/blenderproc"]
    return next((c for c in candidates if c and os.access(c, os.X_OK)), None)


class BlenderInstall:
    """Where Blender lives, whether it's ready, and the one-time setup (run in a background thread)."""

    def __init__(self, install_dir: Path | str = DEFAULT_INSTALL_DIR, launcher: str | None = None):
        self.install_dir = Path(install_dir).expanduser()
        self.launcher = launcher or find_launcher()
        self.setting_up = False
        self.failed = ""
        self.log: deque[str] = deque(maxlen=12)
        self._lock = threading.Lock()

    # ---------- status ----------

    @property
    def app(self) -> Path:
        return self.install_dir / MAC_FOLDER / "Blender.app"

    @property
    def packages(self) -> Path:
        return self.install_dir / "custom-python-packages"

    @property
    def ready(self) -> bool:
        if self.launcher is None or self.setting_up:
            return False
        if sys.platform != "darwin":
            return any(self.install_dir.glob(f"blender-{BLENDER_VERSION}-*")) and self._packages_installed()
        return self.app.is_dir() and (self.app / "Contents/Resources/custom-python-packages").is_symlink() and self._packages_installed()

    def _packages_installed(self) -> bool:
        """BlenderProc writes this file once its first run has installed everything it needs."""
        if sys.platform == "darwin":
            return (self.packages / PACKAGES_DONE).is_file()
        return any(self.install_dir.glob(f"blender-{BLENDER_VERSION}-*/custom-python-packages/{PACKAGES_DONE}"))

    def status(self) -> dict:
        if self.launcher is None:
            state, message = "no_blenderproc", "BlenderProc isn't installed. Run: python -m pip install -r requirements-blender.txt"
        elif self.setting_up:
            state, message = "setting_up", self.log[-1] if self.log else "Starting set-up…"
        elif self.ready:
            state, message = "ready", f"Blender {BLENDER_VERSION} is ready ({self.install_dir})."
        elif self.failed:
            state, message = "failed", self.failed
        else:
            state, message = "missing", "Blender isn't set up yet."
        return {"state": state, "ready": state == "ready", "message": message, "log": list(self.log)}

    # ---------- running the worker ----------

    def command(self, *worker_args: str) -> list[str]:
        return [self.launcher, "run", str(WORKER), "--blender-install-path", str(self.install_dir), *worker_args]

    # ---------- one-time setup ----------

    def start_setup(self) -> bool:
        """Start setting up in the background. False if it's already running or there's nothing to do."""
        with self._lock:
            if self.setting_up or self.ready or self.launcher is None:
                return False
            self.setting_up, self.failed = True, ""
            self.log.clear()
        threading.Thread(target=self._setup, daemon=True, name="blender-setup").start()
        return True

    def _setup(self) -> None:
        try:
            if sys.platform == "darwin":
                self._prepare_mac_app()
            self._say("First start: BlenderProc installs its Python packages (a few minutes)…")
            output = subprocess.run(self.command("--check"), capture_output=True, text=True, cwd=self.install_dir, timeout=3600)
            if "WORKER_READY" not in output.stdout:
                tail = (output.stdout + output.stderr).strip().splitlines()[-3:]
                raise RuntimeError("Blender didn't start: " + " / ".join(tail))
            self._say("Blender is ready.")
        except Exception as error:  # shown on the New run page
            self.failed = f"Set-up failed: {error}"
        finally:
            self.setting_up = False

    def _prepare_mac_app(self) -> None:
        self.install_dir.mkdir(parents=True, exist_ok=True)
        link = self.app / "Contents/Resources/custom-python-packages"
        if self.app.is_dir() and link.is_symlink():
            return
        fresh = self.install_dir / ".Blender-new.app"
        shutil.rmtree(fresh, ignore_errors=True)
        if self.app.is_dir():
            # Launched before without the link (e.g. by BlenderProc itself), so it can't be changed: re-copy it.
            self._say("Copying the existing Blender so it can be prepared…")
            subprocess.run(["ditto", str(self.app), str(fresh)], check=True)
        else:
            self._copy_from_download(fresh)
        self.packages.mkdir(exist_ok=True)
        (fresh / "Contents/Resources/custom-python-packages").symlink_to(self.packages)
        shutil.rmtree(self.app, ignore_errors=True)
        self.app.parent.mkdir(exist_ok=True)
        fresh.rename(self.app)

    def _copy_from_download(self, target: Path) -> None:
        dmg = self.install_dir / f"{MAC_FOLDER}.dmg"
        partial = dmg.with_suffix(".part")
        with urllib.request.urlopen(MAC_DOWNLOAD, timeout=60) as response, open(partial, "wb") as out:
            total, done, shown = int(response.headers.get("Content-Length", 0)), 0, -1
            while chunk := response.read(1 << 20):
                out.write(chunk)
                done += len(chunk)
                if total and (percent := 100 * done // total) // 5 != shown:
                    shown = percent // 5
                    self._say(f"Downloading Blender {BLENDER_VERSION}: {percent}% of {total // 2**20} MB")
        partial.rename(dmg)
        mount = Path(tempfile.mkdtemp(prefix="blender-dmg-"))
        try:
            self._say("Unpacking Blender…")
            subprocess.run(["hdiutil", "attach", "-nobrowse", "-readonly", "-mountpoint", str(mount), str(dmg)], check=True, capture_output=True)
            subprocess.run(["ditto", str(mount / "Blender.app"), str(target)], check=True)
        finally:
            subprocess.run(["hdiutil", "detach", str(mount)], capture_output=True)
            dmg.unlink(missing_ok=True)

    def _say(self, line: str) -> None:
        self.log.append(line)
