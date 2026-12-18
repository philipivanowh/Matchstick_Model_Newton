#!/usr/bin/env bash
# Set up whatever is missing, then run a scene (Suzanne unless you name another).
#
#   ./suzanne.sh                     print Suzanne's results table (no window)
#   ./suzanne.sh live                watch live in Polyscope on this Mac
#   ./suzanne.sh live box_grain      any scene file in my_research/ with a build(), for any mode
#   ./suzanne.sh live slide_angle   
#
# Starts Docker (Colima) if it is not running. run.sh builds the newton-dev image
# the first time. "live" also makes a Python environment with Polyscope the first
# time (in ~/.venvs/polyscope), then runs the simulation in Docker and the viewer
# here; closing the viewer window stops the simulation.
set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-run}"
SCENE="${2:-suzanne}"
VENV="$HOME/.venvs/polyscope"

if [ ! -f "my_research/$SCENE.py" ]; then
    echo "my_research/$SCENE.py not found. Scenes:" $(cd my_research && grep -l "^def build(" *.py | sed 's/\.py$//')
    exit 1
fi

if ! docker info >/dev/null 2>&1; then
    echo "Starting Docker (colima) ..."
    colima start
fi

case "$MODE" in
run)
    exec ./run.sh "my_research/$SCENE.py"
    ;;
viewer)
    exec ./run.sh "my_research/$SCENE.py" --viewer
    ;;
live)
    for f in polylink.py live_scene.py live_view.py; do
        if [ ! -f "my_research/$f" ]; then
            echo "my_research/$f is missing; live mode needs it."
            exit 1
        fi
    done
    if [ ! -x "$VENV/bin/python" ] || ! "$VENV/bin/python" -c "import polyscope" 2>/dev/null; then
        echo "Setting up Polyscope in $VENV (first time only) ..."
        python3 -m venv "$VENV"
        "$VENV/bin/python" -m pip install --quiet --upgrade pip
        "$VENV/bin/python" -m pip install --quiet polyscope
    fi

    # The simulation runs in Docker in the background. stdin from /dev/null keeps it
    # from grabbing this terminal (run.sh only uses -it when stdin is a terminal).
    ./run.sh my_research/live_scene.py "$SCENE" --viewer </dev/null &

    # When this script ends (viewer closed, Ctrl+C, or an error), stop the simulation's
    # container if it is still running. Normally it has already stopped by itself.
    stop_simulation() {
        local ids
        ids="$(docker ps -q --filter ancestor=newton-dev --filter publish=8080)"
        if [ -n "$ids" ]; then
            docker stop $ids >/dev/null
        fi
    }
    trap stop_simulation EXIT

    "$VENV/bin/python" my_research/live_view.py
    ;;
*)
    echo "usage: $0 [run|viewer|live] [scene, default suzanne]"
    exit 1
    ;;
esac
