"""Use accepted collisions to distinguish an occupied destination from a transit cell."""
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from build_go_variant import build_files
from exp_099_occupied_endpoint.build import edits as collision
from exp_100_ball_phase.build import edits as phase

edits = {name: list(replacements) for name, replacements in phase.items()}
edits["planner.go"].extend(collision["planner.go"])
blocker_attacks = [
    ("if e.HP > damage {", """attackBlocker := p.blockedEndpoints[e.Position] && m.Pocket.Coins == 0 &&
            m.HP >= 75 && m.Position.add(facing) == e.Position
        if e.HP > damage && !attackBlocker {"""),
    ("result = append(result, option{action, end, e.Position, 52 + 8*e.Pocket.Coins, false})",
     """score := 52 + 8*e.Pocket.Coins
        if attackBlocker { score += 240 }
        result = append(result, option{action, end, e.Position, score, false})"""),
]
edits["planner.go"].extend(blocker_attacks)

if __name__ == "__main__":
    build_files(OUT, edits, sys.argv[1] if len(sys.argv)>1 else "go")
