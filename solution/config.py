import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODULES_DIR = DATA_DIR / "modules"
DEFAULT_TICKETS = DATA_DIR / "tickets" / "past_tickets.json"
INDEX_DIR = ROOT / "index"
INDEX_FILE = INDEX_DIR / "kb_index.json"

MODULES = ["finance", "inventory", "sales", "procurement", "hr_payroll"]


def load_dotenv(path=ROOT / ".env"):
    # tiny .env reader so we don't need python-dotenv just for this
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "none").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "claude-haiku-5-5")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT_SECONDS", "8"))
# USD per million tokens, only used when an LLM is switched on
LLM_PRICE_IN = float(os.getenv("LLM_PRICE_INPUT_PER_MTOK", "1.0"))
LLM_PRICE_OUT = float(os.getenv("LLM_PRICE_OUTPUT_PER_MTOK", "5.0"))

CANDIDATE_NAME = os.getenv("CANDIDATE_NAME", "Sunil Kumar")

# retrieval score thresholds (scores are roughly 0..1, see retrieval.py).
# Picked by eye from the score spread on the practice set: real matches sat
# around 0.4-1.0, unrelated ones below ~0.3. Only 20 tickets, so treat these
# as rough - they are the first thing to re-check on a bigger labelled set.
MIN_MATCH_SCORE = 0.30
STRONG_MATCH_SCORE = 0.55
