#!/usr/bin/env bash
# Optional simulation environment. Keep the existing XRoboToolkit SDK and ATOM install intact.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH
repo="${1:-../supermimic/th3party/robokit}"
revision=f51a8680e23fbe2cea8e92b4a42c748f6467c3b9
base=.venv/bin/python
envdir=.venv-robokit
"$base" -I -c 'import sys, xrobotoolkit_sdk, deployment; assert sys.version_info[:2] == (3, 10)'
if [[ ! -e "$repo" ]]; then
    git clone --no-checkout https://github.com/openrobokit/robokit.git "$repo"
    git -C "$repo" checkout --detach "$revision"
fi
if [[ ! -d "$repo/.git" || $(git -C "$repo" rev-parse HEAD) != "$revision" ]]; then
    printf 'Expected a RoboKit 1.1.0 checkout at %s (%s). Existing files left in place.\n' "$repo" "$revision" >&2
    exit 1
fi
if [[ ! -e "$envdir" ]]; then
    uv venv --no-project --python "$base" "$envdir"
fi
# Warp 1.19 is the last release for Python 3.10. Viser needs Rich <15.
uv pip install --python "$envdir/bin/python" -e "$repo" 'warp-lang==1.19.0' 'numpy==2.2.6' 'scipy==1.15.3'
site_path=$("$base" -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
"$envdir/bin/python" -I - "$site_path" <<'PY'
from pathlib import Path
import sys
import sysconfig

path = Path(sysconfig.get_path('purelib')) / 'atom_runtime.pth'
# Process ATOM's editable install hooks after the isolated packages, including under python -I.
line = f'import site; site.addsitedir({sys.argv[1]!r})\n'
if path.exists():
    if path.read_text() != line:
        raise SystemExit(f'Unexpected ATOM runtime path in {path}')
else:
    with path.open('x') as stream:
        stream.write(line)
PY
"$envdir/bin/python" -I -c 'from deployment.scripts.xrobot_teleop_to_sim import XRobotStreamer; from robokit.helpers.humanoid_retargeting.online import HumanoidRetargeterOnline; assert XRobotStreamer is not None'
printf 'Walker RoboKit ready. Run source %s/bin/activate\n' "$envdir"
