"""Make both packages importable when running pytest from the component folder."""

from __future__ import annotations

import sys
from pathlib import Path

COMPONENT = Path(__file__).resolve().parents[1]
REPO = COMPONENT.parents[1]

for path in (COMPONENT / "src", REPO / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
