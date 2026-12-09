from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SIZE = 256
STRIDE = 16
GESTURES = ("palm", "like", "peace", "fist")
SEED = 25

runtime = ROOT / ".runtime"
if runtime.is_dir():
    sys.path.insert(0, str(runtime))
