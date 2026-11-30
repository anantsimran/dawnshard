#!/usr/bin/env bash
# Build the Firecracker guest for FirecrackerSandbox: an ext4 rootfs made from the
# sandbox image, with scripts/firecracker/init as PID 1, beside a guest kernel.
#
# Usage, from the repo root on the Linux host, as root so the extracted files keep
# their owners (mkfs.ext4 -d copies them; extracted as uid 1000, the whole rootfs
# would belong to the sandbox user):
#   sudo scripts/firecracker/build_rootfs.sh path/to/vmlinux
#
# The kernel is any uncompressed x86_64 guest kernel Firecracker boots; its
# getting-started guide links the CI-built ones. Output goes to app/history/firecracker/,
# where env.constants.FIRECRACKER_PATH points.
set -euo pipefail

kernel=${1:?usage: build_rootfs.sh path/to/vmlinux}
[ "$(id -u)" -eq 0 ] || { echo "run as root; see the usage above" >&2; exit 1; }
out=app/history/firecracker
mkdir -p "$out"
rm -rf "$out/rootfs"
mkdir "$out/rootfs"

docker build -t dawnshard-sandbox:latest app/src/training/env
container=$(docker create dawnshard-sandbox:latest)
docker export "$container" | tar -x -C "$out/rootfs"
docker rm "$container" >/dev/null
install -m 0755 scripts/firecracker/init "$out/rootfs/sbin/dawnshard-init"

rm -f "$out/rootfs.ext4"
mkfs.ext4 -q -d "$out/rootfs" "$out/rootfs.ext4" 1G
cp "$kernel" "$out/vmlinux"
echo "wrote $out/rootfs.ext4 and $out/vmlinux"
