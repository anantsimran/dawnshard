"""constants.py -- the limits and names every sandbox runtime shares.

One table, so subprocess, runc, gVisor and Firecracker runs are measured under the
same budget and a results row never compares two different limits.
"""

from training.constants import HISTORY_PATH

# Per command: the program gets COMMAND_TIMEOUT_S, then SIGTERM, then SIGKILL after
# KILL_GRACE_S more. Both signals go to its whole process group.
COMMAND_TIMEOUT_S = 10.0
KILL_GRACE_S = 2.0
# The host gives up on a command this long after its own timeout should have fired;
# only a sandbox that stopped enforcing its timeout reaches it.
HOST_BACKSTOP_S = 10.0

CPU_SECONDS = 10
MEMORY_BYTES = 512 * 1024 * 1024
NANO_CPUS = 1_000_000_000  # one CPU
MAX_PIDS = 64
# Bytes of stdout and of stderr returned to the caller. The program can write more
# (up to MAX_FILE_BYTES, or the work dir's size), and the rest is dropped.
OUTPUT_CAP_BYTES = 16 * 1024
MAX_FILE_BYTES = 16 * 1024 * 1024
WORK_DIR_BYTES = 64 * 1024 * 1024

# Inside the container image and the microVM rootfs, both built from env/Dockerfile.
SANDBOX_IMAGE = "dawnshard-sandbox:latest"
SANDBOX_USER = "sandbox"
WORK_DIR = "/work"

# The microVM's kernel and rootfs, built by scripts/firecracker/build_rootfs.sh.
FIRECRACKER_PATH = HISTORY_PATH / "firecracker"

# An episode ends after this many tool calls, or this many model tokens.
MAX_TURNS = 8
TOKEN_BUDGET = 16_000
