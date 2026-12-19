"""Export RoyaleSim 0.1.55's unit-type table for the RoyaleFish 12.67M adapter (run once by hand).

Usage (royalesim installed in a separate folder, not in the app's .venv):
    python export_units.py <folder containing the royalesim package>

Writes units.json next to this file. royalefish_adapter.py loads it automatically: unit embedding row = index + 1,
exactly as RoyaleFish's prepare_dataset.encode does (row 0 = no unit type).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, sys.argv[1])
import royalesim  # noqa: E402

b = royalesim.Battle(card_names=None, slot_of_k=[[0, 1, 2]] * 2)
units = json.loads(b.unit_types_json())
cat = json.loads(b.catalogue_json())
meta = json.loads((HERE / "meta.json").read_text())

vocab_ok = ["<pad>", "<king>", "<princess>", "<unknown>"] + [r[0] for r in cat] == meta["vocab"]
print(f"royalesim {getattr(royalesim, '__version__', '?')}: {len(units)} unit types, model expects up to {meta['units'] - 1}")
print(f"card list matches the model's vocabulary: {vocab_ok}")
if len(units) + 1 > meta["units"]:
    sys.exit("More unit types than the model has rows: wrong royalesim version, units.json NOT written.")
if not vocab_ok:
    print("Warning: card list differs from the model's; the unit table may be from another version.")
(HERE / "units.json").write_text(json.dumps(units))
print(f"wrote {HERE / 'units.json'} (first units: {units[:6]})")
