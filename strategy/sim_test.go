package strategy

import (
	"context"
	"fmt"
	"math/rand"
	"os"
	"slices"
	"testing"
)

// Synthetic navigation trials isolate routing with a short-range sensor and
// endpoint reservations. Combat, respawns and gear are outside this model.
const simSize = 173

var simExit = Point{simSize / 2, simSize / 2}

type simCourse struct {
	walls [simSize][simSize]bool
	coins [simSize][simSize]bool
	balls []Trap
}

func newCourse(seed int64, maze, sweepers bool) (*simCourse, []Mouse) {
	rng := rand.New(rand.NewSource(seed))
	course := &simCourse{}
	for x := 0; x < simSize; x++ {
		for y := 0; y < simSize; y++ {
			course.walls[x][y] = x <= 5 || x >= 110 || y <= 62 || y >= 110
		}
	}
	if maze {
		for i, x := range []int{27, 47, 67} {
			gap := []int{74, 98, 78}[i] + rng.Intn(7) - 3
			for y := 63; y < 110; y++ {
				course.walls[x][y] = y < gap-2 || y > gap+2
			}
		}
	}
	var team []Mouse
	for i := 0; i < 7; i++ {
		y := 74 + 4*i
		team = append(team, Mouse{
			ID: fmt.Sprintf("agent-%d", i), Position: Point{10, y},
			Speed: 8, HP: 100, Facing: "right",
		})
		for x := 14; x < 82; x += 9 {
			at := x + rng.Intn(5) - 2
			row := y + rng.Intn(3) - 1
			if !course.walls[at][row] {
				course.coins[at][row] = true
			}
		}
	}
	if sweepers {
		for _, x := range []int{22, 52, 80} {
			course.balls = append(course.balls, Trap{
				Position: Point{x, 68 + rng.Intn(35)}, Type: "ball", Facing: "down",
			})
		}
	}
	return course, team
}

// A shorter range than the movement speed exercises speculative steps.
func (c *simCourse) observe(a *Arena, sight int) {
	var seen [simSize][simSize]bool
	var frontier []Point
	for _, m := range a.Mice {
		frontier = append(frontier, m.Position)
	}
	for depth := 0; depth <= sight; depth++ {
		var next []Point
		for _, pos := range frontier {
			x, y := pos[0], pos[1]
			if seen[x][y] {
				continue
			}
			seen[x][y] = true
			if c.walls[x][y] {
				a.Walls = append(a.Walls, pos)
				continue
			}
			a.Cells = append(a.Cells, pos)
			if c.coins[x][y] {
				a.Coins = append(a.Coins, pos)
			}
			for _, step := range directions {
				next = append(next, pos.add(step))
			}
		}
		frontier = next
	}
	for _, ball := range c.balls {
		if seen[ball.Position[0]][ball.Position[1]] {
			a.Traps = append(a.Traps, ball)
		}
	}
}

func (c *simCourse) sweep() map[Point]bool {
	hit := make(map[Point]bool)
	for i, ball := range c.balls {
		step := 1
		if ball.Facing == "up" {
			step = -1
		}
		hit[ball.Position] = true
		for j := 0; j < 6; j++ {
			if c.walls[ball.Position[0]][ball.Position[1]+step] {
				step = -step
			}
			ball.Position[1] += step
			hit[ball.Position] = true
		}
		ball.Facing = "down"
		if step < 0 {
			ball.Facing = "up"
		}
		c.balls[i] = ball
	}
	return hit
}

type simStats struct {
	escapes, banked, steps, walls, collisions, hits int
}

func (c *simCourse) advance(t *testing.T, a Arena, cmd Command, stats *simStats) ([]Mouse, []Move) {
	if cmd.RoundID != a.RoundID || cmd.TurnNo != a.TurnNo {
		t.Fatal("command refers to another turn")
	}
	if cmd.Recall {
		if len(a.Mice) > 2 || len(cmd.Mice) > 0 {
			t.Fatal("invalid recall")
		}
		return nil, nil
	}
	swept := c.sweep()
	reserved := make(map[Point]bool)
	for _, m := range a.Mice {
		reserved[m.Position] = true
	}
	actions := make(map[string]Action)
	for _, action := range cmd.Mice {
		if _, repeated := actions[action.ID]; repeated || !slices.ContainsFunc(a.Mice, func(m Mouse) bool { return m.ID == action.ID }) {
			t.Fatalf("unknown or duplicate agent %s", action.ID)
		}
		actions[action.ID] = action
	}
	var survivors []Mouse
	var moves []Move
	for _, m := range a.Mice {
		start := m.Position
		delete(reserved, start)
		act := actions[m.ID]
		if !legalReplayAction(a, m, act) {
			t.Fatalf("invalid action for %s: %+v", m.ID, act)
		}
		path := act.Path
		mv := Move{MouseID: m.ID, Action: "move", Requested: len(path)}
		route := []Point{start}
		for _, dest := range path {
			if c.walls[dest[0]][dest[1]] {
				stats.walls++
				mv.Reason = "wall"
				break
			}
			route = append(route, dest)
		}
		for reserved[route[len(route)-1]] {
			route = route[:len(route)-1]
			mv.Reason = "collision"
		}
		if mv.Reason == "collision" {
			stats.collisions++
		}
		for _, pos := range route {
			if swept[pos] {
				stats.hits++
				m.HP -= 75
				break
			}
		}
		mv.Steps = len(route) - 1
		stats.steps += mv.Steps
		m.Position = route[mv.Steps]
		if mv.Steps > 0 {
			prev := route[mv.Steps-1]
			m.Facing = headings[slices.Index(directions[:], m.Position.sub(prev))]
		} else if act.Facing != "" {
			m.Facing = act.Facing
			mv.Action = "turn"
		} else if len(path) == 0 {
			mv.Action = "wait"
		}
		mv.Position, mv.Alive, mv.Completed = m.Position, m.HP > 0, mv.Reason == ""
		moves = append(moves, mv)
		if !mv.Alive {
			continue
		}
		reserved[m.Position] = true
		x, y := m.Position[0], m.Position[1]
		if c.coins[x][y] && m.Pocket.Coins < 5 {
			m.Pocket.Coins++
			c.coins[x][y] = false
		}
		if m.Position == simExit {
			stats.escapes++
			stats.banked += m.Pocket.Coins
			continue
		}
		survivors = append(survivors, m)
	}
	return survivors, moves
}

// Run with DATS_SIM=1 go test -run TestSimulation -v -count=1.
func TestSimulation(t *testing.T) {
	if os.Getenv("DATS_SIM") != "1" {
		t.Skip("set DATS_SIM=1 for closed-loop comparisons")
	}
	cases := []struct {
		name           string
		sight          int
		maze, sweepers bool
	}{
		{"open", 11, false, false},
		{"maze", 11, true, false},
		{"fog", 5, true, false},
		{"hazards", 11, true, true},
	}
	for _, variant := range []struct {
		name   string
		config Config
	}{
		{"full", Config{}},
		{"greedy", Config{NoSearch: true}},
		{"no-risk", Config{NoRisk: true}},
		{"no-prior", Config{NoPrior: true}},
		{"no-beam", Config{NoBeam: true}},
		{"no-scout", Config{NoScout: true}},
		{"no-hazards", Config{NoHazards: true}},
	} {
		t.Run(variant.name, func(t *testing.T) {
			for _, trial := range cases {
				t.Run(trial.name, func(t *testing.T) {
					var stats simStats
					unfinished := 0
					for _, seed := range []int64{17, 29, 43} {
						planner := NewPlanner()
						planner.Config = variant.config
						course, team := newCourse(seed, trial.maze, trial.sweepers)
						var moves []Move
						for turn := 1; turn <= 40 && len(team) > 0; turn++ {
							a := Arena{
								RoundID: trial.name, TurnNo: turn, Mice: team, Moves: moves,
								Size: Point{simSize, simSize}, NextTurnIn: 1.5,
							}
							course.observe(&a, trial.sight)
							cmd := planner.Plan(context.Background(), a)
							team, moves = course.advance(t, a, cmd, &stats)
						}
						unfinished += len(team)
					}
					t.Logf("%+v unfinished=%d", stats, unfinished)
				})
			}
		})
	}
}
