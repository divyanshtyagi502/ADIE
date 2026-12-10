"""Makes api/ and ml/ importable from the tests, mirroring what api/main.py does."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("api", "ml"):
    sys.path.insert(0, os.path.join(ROOT, sub))
