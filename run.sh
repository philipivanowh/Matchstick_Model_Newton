#!/usr/bin/env bash
# Run a Python script in the Newton container.
#
#   ./run.sh                                       run matchstick_implementation/scene.py
#   ./run.sh matchstick_implementation/other.py    run another script
#   ./run.sh [script] --viewer                     also publish port 8080 for a viewer
#
# Arguments after the script name are passed to the script.
set -uo pipefail

cd "$(dirname "$0")"

# Check Docker and build the image if missing
if ! docker info >/dev/null 2>&1; then
    echo "Docker is not running. Start it with:"
    echo "    colima start"
    exit 1
fi

if ! docker image inspect newton-dev >/dev/null 2>&1; then
    echo "Building the Newton container. This happens once and takes a few minutes."
    docker build --platform linux/amd64 -t newton-dev -f docker/Dockerfile . || exit 1
    echo "Done building."
fi

# Host-side Polyscope environment
source ~/.venvs/polyscope/bin/activate

SCRIPT="matchstick_implementation/scene.py"
if [ $# -gt 0 ] && [[ "$1" != -* ]]; then
    SCRIPT="$1"
    shift
fi

# Allocate a TTY only when interactive, so Ctrl+C reaches the container
TTY_FLAGS=""
if [ -t 0 ]; then TTY_FLAGS="-it"; fi

# Publish port 8080 only for --viewer, so a forgotten viewer doesn't block other runs
PORT_FLAGS=""
for arg in "$@"; do
    if [ "$arg" = "--viewer" ]; then PORT_FLAGS="-p 8080:8080"; fi
done

# A stale viewer holds the port; Docker's own error for this is unclear
if [ -n "$PORT_FLAGS" ]; then
    STALE="$(docker ps -q --filter publish=8080)"
    if [ -n "$STALE" ]; then
        echo "The viewer is already running from an earlier session."
        echo "Stop it with:"
        echo "    docker rm -f $STALE"
        exit 1
    fi
fi

docker run --rm $TTY_FLAGS \
    -v "$PWD":/workspace \
    -v newton-warp-cache:/warp-cache \
    -e PYTHONPATH=/workspace/newton \
    $PORT_FLAGS \
    newton-dev python -u "$SCRIPT" "$@" 2>&1 \
  | { grep -v -e "load on device" -e "Could not find or load the NVIDIA CUDA driver" || true; }

exit "${PIPESTATUS[0]}"
