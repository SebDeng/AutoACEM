"""``python -m autoacem`` — the entry desktop launchers double-click through.

``pythonw -m autoacem console`` opens the Qt console with no console window,
which is what makes a plain desktop icon possible on Windows and macOS.
"""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
