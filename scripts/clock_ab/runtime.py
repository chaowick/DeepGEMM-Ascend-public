"""仅配置子进程的 CANN 环境，并有界收尾本次创建的进程组。"""
import os
from pathlib import Path
import signal
import subprocess


def cann_command(command, cann_root, overrides):
    root = Path(cann_root).resolve()
    assert (root / 'set_env.sh').is_file(), 'missing_cann_set_env'
    return ['bash', '-c', 'source "$1" >/dev/null || exit $?; shift; exec "$@"',
            'clock-ab', str(root / 'set_env.sh'), 'env',
            'ASCEND_HOME_PATH=' + str(root), 'ASCEND_TOOLKIT_HOME=' + str(root),
            'ASCEND_OPP_PATH=' + str(root / 'opp'), 'ASCEND_AICPU_PATH=' + str(root),
            *[name + '=' + str(value) for name, value in overrides.items()],
            *map(str, command)]


def run_owned(command, *, cwd, timeout):
    process = subprocess.Popen(command, cwd=cwd, start_new_session=True)
    try:
        return process.wait(timeout=timeout)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
