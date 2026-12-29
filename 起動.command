#!/bin/zsh
cd "$(dirname "$0")"
python3 -c "import numpy, scipy" 2>/dev/null || { echo "numpy と scipy が必要です: python3 -m pip install --user numpy scipy"; read; exit 1; }
exec python3 server.py
