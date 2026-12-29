import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('DATA_DIR', ROOT / 'data'))
OUT = Path(os.environ.get('OUT_DIR', ROOT / 'outputs'))
VIMQ = DATA / 'vimq_nested'
SILVER = DATA / 'silver'
