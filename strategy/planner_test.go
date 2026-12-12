package strategy

import (
	"context"
	"slices"
	"testing"
)

// A carrier must never take a five-step shortcut through the known sweep of
// a ball, even if the destination itself would be clear.
func TestBallCrossingAndRoundReset(t *testing.T) {
	a := Arena{Size: Point{13, 13}, RoundID: "first", TurnNo: 8,
		Mice:  []Mouse{{ID: "carrier", Position: Point{1, 6}, HP: 100, Speed: 8, Pocket: Pocket{Coins: 5}}},
		Traps: []Trap{{Type: "ball", Position: Point{3, 4}, Facing: "down"}}}
	for x := 1; x <= 6; x++ {
		a.Cells = append(a.Cells, Point{x, 6})
	}
	p := NewPlanner()
	cmd := p.Plan(context.Background(), a)
	for _, act := range cmd.Mice {
		if slices.Contains(act.Path, Point{3, 6}) {
			t.Fatalf("route crosses rolling ball: %v", act)
		}
	}
	a.Traps = nil
	a.RoundID = "next"
	cmd = p.Plan(context.Background(), a)
	if len(cmd.Mice) != 1 || len(cmd.Mice[0].Path) != 5 || cmd.Mice[0].Path[4] != (Point{6, 6}) {
		t.Fatalf("old danger leaked into clear corridor: %v", cmd)
	}
}

// On a replay the actual mouse can have taken a completely different path.
// Never label a guessed path as safely traversed.
func TestUnrelatedMoveDoesNotCertifyFloor(t *testing.T) {
	a := Arena{RoundID: "round", Size: Point{13, 13}, TurnNo: 1,
		Mice: []Mouse{{ID: "m", Position: Point{2, 6}, HP: 100, Speed: 8}}}
	for x := 2; x <= 6; x++ {
		a.Cells = append(a.Cells, Point{x, 6})
	}
	p := NewPlanner()
	p.ObserveOnly = true
	p.Plan(context.Background(), a)
	a.TurnNo++
	a.Moves = []Move{{MouseID: "m", Action: "move", Requested: 4, Steps: 4, Position: Point{6, 6}, Completed: true, Alive: true}}
	a.Mice = nil
	p.Plan(context.Background(), a)
	if p.board.tiles[p.board.index(Point{4, 6})].crossed {
		t.Fatal("unobserved intermediate step certified")
	}
}

func TestHatchReactivation(t *testing.T) {
	a := Arena{RoundID: "maze", Size: Point{13, 13}, TurnNo: 18, Moves: []Move{{Reason: "trap", Position: Point{6, 4}}}}
	p := NewPlanner()
	p.Plan(context.Background(), a)
	i := p.board.index(Point{6, 4})
	s := search{mouse: Mouse{HP: 50}, turn: 22, speed: 8}
	if p.stepCost(s, i, 1) < 0 {
		t.Fatal("hatch should be disarmed on N+5")
	}
	s.turn++
	if p.stepCost(s, i, 1) >= 0 {
		t.Fatal("lethal hatch open at N+6")
	}
}
