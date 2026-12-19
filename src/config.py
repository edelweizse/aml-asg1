from pathlib import Path

A, B, C, D = 3, 0, 4, 1
SEED = A*1000 + B*100 + C*10 + D
HIDDEN_SIZE = 100 + 10*D

NUM_CLASSES = 43
IMG_SIZE = 32

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
EXP_LOG_PATH = ROOT / "exps.csv"