from pathlib import Path
import sys

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent))
from build_go_variant import build_files

edits = {"game.go": [("type Arena struct {", """type Arena struct {
    PastFloor []Point `json:"_gtPastFloor"`
    PastWalls []Point `json:"_gtPastWalls"`""")],
    "planner.go": [("p.board = newWorld(a)", """p.board = newWorld(a)
        for _, pt := range a.PastFloor { p.board.reveal(pt, floor) }
        for _, pt := range a.PastWalls { p.board.reveal(pt, wall) }""")],
    "world.go": [
    ("type world struct {", "type world struct {\n    ballAnchors map[ballLane]ballAnchor"),
    ("w.predictBalls(a)", "w.predictBalls(a)\n    w.rememberBallLanes(a)"),
    ("func (w *world) exitDistances()", (out/"phase.go.inc").read_text()+"\nfunc (w *world) exitDistances()"),
]}
if __name__ == "__main__":
    build_files(out, edits, sys.argv[1] if len(sys.argv)>1 else "go")
