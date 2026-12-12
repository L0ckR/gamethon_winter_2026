from pathlib import Path
import sys

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent))
from build_go_variant import build

old = "cost += 1 + s.risk/25"
new = """cost += 1 + s.risk/25
        if s.mouse.HP <= 50 && s.mouse.Equipment.Cap == 0 {
            cost += 4
        }"""

build(out, old, new, sys.argv[1] if len(sys.argv) > 1 else "go")
