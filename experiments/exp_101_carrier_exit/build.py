"""Build the exp_100 planner with confirmed exits and safer routing for wounded carriers."""
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from build_go_variant import build_files
from exp_100_ball_phase.build import edits as parent_edits

edits = {name: list(replacements) for name, replacements in parent_edits.items()}
edits["game.go"].append(("type Arena struct {", """type Arena struct {
    EvacuationCells []Point
    PastExits []Point `json:"_gtPastExits"`"""))
edits["world.go"] += [
    ("type world struct {", "type world struct {\n    knownExits map[int]bool"),
    ("w.exitDistances()", """if w.knownExits == nil { w.knownExits = make(map[int]bool) }
    for _, list := range [][]Point{a.PastExits, a.EvacuationCells} {
        for _, pt := range list {
            if w.contains(pt) {
                i := w.index(pt)
                w.knownExits[i] = true
                w.tiles[i].terrain = floor
            }
        }
    }
    w.exitDistances()"""),
    ("""start := w.index(w.center)
	if w.tiles[start].terrain != floor {
		return
	}
	w.tiles[start].exit = 1
	w.queue = append(w.queue, start)""", """for i := range w.knownExits {
        w.tiles[i].exit = 1
        w.queue = append(w.queue, i)
    }
    if len(w.queue) == 0 {
        start := w.index(w.center)
        if w.tiles[start].terrain != floor { return }
        w.tiles[start].exit = 1
        w.queue = append(w.queue, start)
    }"""),
]
edits["planner.go"].append(("idle.action.Heal = 1", """idle.action.Heal = 1
        // At 75 HP another rolling-ball hit is fatal.
        if m.Pocket.Coins > 0 && m.Equipment.Cap == 0 && m.HP <= 25 && m.Pocket.Cheese >= 2 {
            idle.action.Heal = 2
        }"""))
edits["routing.go"] = [
    ("cost += 1 + s.risk/25", """cost += 1 + s.risk/25
        if s.mouse.HP <= 50 && s.mouse.Equipment.Cap == 0 { cost += 4 }"""),
    ("if pos == w.center {", """if w.knownExits[i] && n.steps <= s.speed {
            score += 1000
        } else if len(w.knownExits) == 0 && pos == w.center {"""),
    ("if t.terrain == unknown || (startExit", "if (i != s.start && w.knownExits[i]) || t.terrain == unknown || (startExit"),
]
build_files(OUT, edits, sys.argv[1] if len(sys.argv)>1 else "go")
