from pathlib import Path
import sys

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent))
from build_go_variant import build_files

record = """if move.Reason == "spawn" && move.Steps < len(cmd.Path) && w.contains(move.Position) {
                to := cmd.Path[move.Steps]
                if w.contains(to) && to.distance(move.Position) == 1 {
                    from := w.index(move.Position)
                    for dir, off := range w.offsets {
                        if from+off == w.index(to) {
                            w.tiles[from].blockedSpawn |= 1 << dir
                        }
                    }
                }
            }
            """
edits = {
    "world.go": [
        ("type tile struct {", "type tile struct {\n    blockedSpawn uint8"),
        ("if move.Steps < len(cmd.Path) && (move.Reason", record + "if move.Steps < len(cmd.Path) && (move.Reason"),
    ],
    "routing.go": [
        ("for _, off := range w.offsets {", """for dir, off := range w.offsets {
            if t.blockedSpawn & (1 << dir) != 0 { continue }"""),
    ],
}
build_files(out, edits, sys.argv[1] if len(sys.argv) > 1 else "go")
