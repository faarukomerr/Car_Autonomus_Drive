#!/usr/bin/env bash
# start_antigravity.sh
# 1-Click Installer and Launcher for the Antigravity ADAS Web Simulation

set -e

echo "🚀 Welcome to ANTIGRAVITY OS Simulation Launcher"
echo "--------------------------------------------------"

echo "📦 1. Checking Dependencies..."
pip install -r requirements.txt > /dev/null 2>&1 || true

echo "🗄️  2. Initializing PostgreSQL Database (if needed)..."
python3 scripts/init_db.py

echo "🌐 3. Launching FastAPI Simulation Engine..."
# Run simulation server in the background
PYTHONPATH=. python3 scripts/run_db_simulation.py &
SIM_PID=$!

# Give it a second to boot up
sleep 3

echo "🖥️  4. Opening Digital Cockpit in Browser..."
if which xdg-open > /dev/null; then
  xdg-open http://localhost:8090
elif which open > /dev/null; then
  open http://localhost:8090
else
  echo "🌐 Please open your browser to: http://localhost:8090"
fi

echo "✅ System Active. Press [CTRL+C] to stop."
wait $SIM_PID
