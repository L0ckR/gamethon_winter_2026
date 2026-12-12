from pathlib import Path
import sys

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent))
from build_go_variant import build

old = "if t.loot == bag && t.visits == 0 {"
new = """vulnerableCarrier := m.HP <= 50 && m.Equipment.Cap == 0 && m.Pocket.Coins >= 5+2*m.Equipment.Belt
	if t.loot == bag && t.visits == 0 && !vulnerableCarrier {"""

build(out, old, new, sys.argv[1] if len(sys.argv) > 1 else "go")
