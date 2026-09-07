"""Restore FL-FD CLI from the last Phase13 bytecode."""
from pathlib import Path
import sys

_TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))
from exec_pyc import exec_pyc

exec_pyc(__file__, globals())
if __name__ == "__main__":
    main()  # noqa: F821
