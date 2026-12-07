#!/usr/bin/env bash

# source this file to store the python environment location
AOE_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export AOE_SCRIPT_DIR

aoe_env(){

    # Create the virtual environment if it doesn't exist.
    if [ ! -f "$AOE_SCRIPT_DIR/venv/bin/activate" ]; then
        echo "Creating Python virtual environment..."
        /usr/bin/python3 -m venv --system-site-packages "$AOE_SCRIPT_DIR/venv"
    fi

    # Upgrade pip in the virtual environment.
    "$AOE_SCRIPT_DIR/venv/bin/python" -m pip install --upgrade pip

    # Install or update required Python packages.
    "$AOE_SCRIPT_DIR/venv/bin/python" -m pip install -r "$AOE_SCRIPT_DIR/requirements.txt"

}

aoe_lint(){
    # change directory
    CUR_DIR="$PWD"
    cd "$AOE_SCRIPT_DIR"
    
    # execute pylint excluding environment and exploration files
    "$AOE_SCRIPT_DIR/venv/bin/python" -m pylint --ignore=venv,explore .

    # return to directory
    cd "$CUR_DIR"
}


aoe_agent(){

    # Define the virtual environment location.
    VENV="$AOE_SCRIPT_DIR/venv"

    # Execute the agent.py
    "$VENV/bin/python" "$AOE_SCRIPT_DIR/agent.py"

}
echo "source $AOE_SCRIPT_DIR/script.sh"
