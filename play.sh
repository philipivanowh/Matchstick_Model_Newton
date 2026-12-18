#!/usr/bin/env bash
# Run a scene, setting up anything missing. Defaults to the suzanne scene.
#
#   ./play.sh                        print the results table
#   ./play.sh viewer box_grain       browser viewer at http://localhost:8080
#   ./play.sh live slide_angle       live Polyscope view on the host
#   ./play.sh live ski               skiing game (left/right arrow keys)
#
# Starts Docker (Colima) if needed. "live" creates ~/.venvs/polyscope on first use,
# runs the simulation in Docker and the viewer locally; closing the viewer stops both.
set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-run}"
SCENE="${2:-suzanne}"
VENV="$HOME/.venvs/polyscope"

if [ ! -f "matchstick_implementation/$SCENE.py" ]; then
    echo "matchstick_implementation/$SCENE.py not found. Scenes:" $(cd matchstick_implementation && grep -l "^def build(" *.py | sed 's/\.py$//')
    exit 1
fi

if ! docker info >/dev/null 2>&1; then
    echo "Starting Docker (colima) ..."
    colima start
fi

case "$MODE" in
run)
    exec ./run.sh "matchstick_implementation/$SCENE.py"
    ;;
viewer)
    exec ./run.sh "matchstick_implementation/$SCENE.py" --viewer
    ;;
live)
    if ! "$VENV/bin/python" -c "import polyscope" 2>/dev/null; then
        echo "Setting up Polyscope in $VENV (first time only) ..."
        python3 -m venv "$VENV"
        "$VENV/bin/python" -m pip install --quiet polyscope
    fi

    # Simulation in the background; stdin from /dev/null so it doesn't take the terminal
    ./run.sh matchstick_implementation/live_scene.py "$SCENE" --viewer </dev/null &

    # Stop the simulation on any exit (window closed, Ctrl+C, error)
    stop_simulation() {
        local ids
        ids="$(docker ps -q --filter ancestor=newton-dev --filter publish=8080)"
        if [ -n "$ids" ]; then
            docker stop $ids >/dev/null
        fi
    }
    trap stop_simulation EXIT

    "$VENV/bin/python" matchstick_implementation/live_view.py
    ;;
*)
    echo "usage: $0 [run|viewer|live] [scene]"
    exit 1
    ;;
esac
