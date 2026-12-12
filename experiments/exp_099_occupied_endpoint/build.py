from pathlib import Path
import sys

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent))
from build_go_variant import build_files

update = """occupied := make(map[Point]bool, len(a.Enemy))
    for _, enemy := range a.Enemy {
        occupied[enemy.Position] = true
    }
    for cell := range p.blockedEndpoints {
        if !occupied[cell] {
            delete(p.blockedEndpoints, cell)
        }
    }
    if !p.ObserveOnly && p.last.RoundID == a.RoundID && p.last.TurnNo+1 == a.TurnNo {
        for _, mv := range a.Moves {
            if mv.Action != "move" || mv.Reason != "collision" { continue }
            for _, order := range p.last.Mice {
                path := order.Path
                if order.ID != mv.MouseID || order.Target != "" || len(path) != mv.Requested ||
                    mv.Steps < 0 || mv.Steps >= len(path) { continue }
                if mv.Steps > 0 && path[mv.Steps-1] != mv.Position { continue }
                endpoint := path[len(path)-1]
                if occupied[endpoint] && endpoint == path[mv.Steps] {
                    p.blockedEndpoints[endpoint] = true
                }
            }
        }
    }
    """
filter_options = """choices[i] = slices.DeleteFunc(choices[i], func(o option) bool {
            return o.action.Target == "" && len(o.action.Path) > 0 && p.blockedEndpoints[o.end]
        })
        """
edits = {"planner.go": [
    ("type Planner struct {", "type Planner struct {\n    blockedEndpoints map[Point]bool"),
    ("p.board = newWorld(a)", "p.board = newWorld(a)\n        p.blockedEndpoints = make(map[Point]bool)"),
    ("p.board.update(a)", update + "p.board.update(a)"),
    ("choices[i] = append(choices[i], idle)", filter_options + "choices[i] = append(choices[i], idle)"),
]}
if __name__ == "__main__":
    build_files(out, edits, sys.argv[1] if len(sys.argv) > 1 else "go")
