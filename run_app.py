"""Double-click entry point (or: python run_app.py)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)                        # relative paths work wherever it is launched from
sys.path.insert(0, HERE)

from src.webapp import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
