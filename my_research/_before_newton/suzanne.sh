#!/usr/bin/env bash
# Run a scene, setting up whatever is missing. The scene defaults to suzanne.
#
#   ./suzanne.sh                     print the results table
#   ./suzanne.sh viewer box_grain    watch in the browser at http://localhost:8080
#   ./suzanne.sh live slide_angle    watch live in Polyscope on this Mac
#
# Starts Docker (Colima) if needed. "live" makes a Python environment with Polyscope
# the first time (~/.venvs/polyscope), runs the simulation in Docker and the viewer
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
    if ! "$VENV/bin/python" -c "import polyscope" 2>/dev/null; then
        echo "Setting up Polyscope in $VENV (first time only) ..."
        python3 -m venv "$VENV"
        "$VENV/bin/python" -m pip install --quiet polyscope
    fi

    # Simulation in Docker, in the background. Input from /dev/null so it does not grab this terminal.
    ./run.sh my_research/live_scene.py "$SCENE" --viewer </dev/null &

    # When this script ends (window closed, Ctrl+C, error), stop the simulation if it still runs.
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
    echo "usage: $0 [run|viewer|live] [scene]"
    exit 1
    ;;
esac
