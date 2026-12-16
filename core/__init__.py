"""RegVAR implementation and serialization-compatible source packages."""
import sys
from pathlib import Path

# Existing fitted objects refer to src.training.*; preserve those module names.
_core = str(Path(__file__).resolve().parent)
if _core not in sys.path:
    sys.path.insert(0, _core)
