import sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data.preprocessing import preprocess_offers, create_splits

cfg_path = sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == "--config" else "config/config.yaml"
cfg = yaml.safe_load((ROOT / cfg_path).read_text(encoding="utf-8"))

offers = preprocess_offers(ROOT / cfg["paths"]["raw_offers"], ROOT / cfg["paths"]["clean_offers"])
splits = create_splits(offers, ROOT / cfg["paths"]["splits"], **cfg["splits"], seed=cfg["seed"])
print(f"cleaned={len(offers)}, dev={len(splits['dev_ids'])}, holdout={len(splits['holdout_ids'])}")
