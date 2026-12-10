"""The service imports neither torch nor graspgenx until the backend is
built, so it runs its tests with no GPU."""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_importing_the_app_and_the_backend_module_leaves_torch_and_graspgenx_out():
    # A new process, so the modules that other tests import have no effect.
    code = (
        "import sys\n"
        "import grasp_service.app, grasp_service.graspgenx_backend\n"
        "import grasp_service.__main__\n"
        "print(sorted(m for m in sys.modules"
        " if m.split('.')[0] in ('torch', 'graspgenx')))\n"
    )
    run = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "[]"
