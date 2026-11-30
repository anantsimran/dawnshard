# The sandbox image for DockerSandbox (runc and runsc) and, exported to ext4 by
# scripts/firecracker/build_rootfs.sh, the microVM rootfs. It holds Python and a
# non-root user and nothing else: the program under test gets no tools it does not need.
FROM python:3.12-slim

RUN useradd --uid 1000 --create-home sandbox \
    && mkdir /work \
    && chmod 1777 /work

USER sandbox
WORKDIR /work
