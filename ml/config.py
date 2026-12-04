"""
Shared settings for every ML script.

Change things HERE, not inside the other scripts, so record.py,
train_rf.py and classify_live.py always agree with each other.
"""
from pathlib import Path

# ---------- MQTT ----------
BROKER_HOST = "localhost"   # the laptop running Mosquitto
BROKER_PORT = 1883

TOPIC_IMU = "wand/imu"         # wand -> laptop, batches of samples
TOPIC_TRIGGER = "wand/trigger" # wand -> laptop, grip pressed / released
TOPIC_MODE = "wand/mode"       # laptop -> wand, "record" or "play"
TOPIC_SPELL = "wand/spell"     # classifier -> game

# ---------- Gestures ----------
# "junk" = random movement that is NOT a spell. Training on it teaches
# the model to say "that was nothing" instead of guessing a spell.
GESTURES = ["horizontal", "vertical", "slash", "backslash", "vee", "caret", "circle", "zigzag"]  # same names as the game
JUNK = "junk"
LABELS = GESTURES + [JUNK]

# ---------- Signal ----------
SAMPLE_RATE_HZ = 100
CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz"]  # accel in g, gyro in deg/s
RESAMPLE_N = 64          # every cast is stretched/squashed to 64 samples
MIN_SAMPLES = 15         # casts shorter than 0.15 s are thrown away
MAX_CAST_SECONDS = 3.0   # longer than this = grip held by accident

# ---------- Model ----------
N_TREES = 30     # small enough to fit on the ESP32 later
MAX_DEPTH = 10
DEFAULT_THRESHOLD = 0.6  # below this confidence, no spell is cast
MIN_THRESHOLD = 0.4      # train_rf.py never picks a threshold below this,
                         # so a lucky test set can't make the game trigger-happy

# ---------- Paths ----------
ROOT = Path(__file__).resolve().parent.parent   # the spellcaster/ folder
RAW_DIR = ROOT / "data" / "raw"                 # data/raw/<person>/<gesture>_<n>.csv
MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "rf.joblib"
RESULTS_DIR = Path(__file__).resolve().parent / "eval"
