package strategy

import (
	"context"
	"os"
	"slices"
	"testing"
)

// Four independent decisions on each recorded map. The model knows only the
// team's past observations at the start. Afterwards the evaluator reveals
// short rays from simulated positions; it blocks every unmapped cell.
// This measures local navigation only, not a counterfactual game score.
const windowTurns = 4

type windowResult struct {
	count, wins, ties int
	recorded, planned float64
}

func (r *windowResult) add(a Arena, start, actual, alternative Point) {
	r.count++
	r.recorded += replayRadius(a.Size, start) - replayRadius(a.Size, actual)
	r.planned += replayRadius(a.Size, start) - replayRadius(a.Size, alternative)
	if replayRadius(a.Size, actual) > replayRadius(a.Size, alternative) {
		r.wins++
	}
	if replayRadius(a.Size, actual) == replayRadius(a.Size, alternative) {
		r.ties++
	}
}

func windowBaseline(frames []Arena, id string) (end Point, clean, ok bool) {
	clean = true
	for _, a := range frames[1:] {
		index := slices.IndexFunc(a.Moves, func(m Move) bool { return m.MouseID == id })
		if index < 0 {
			return end, false, false
		}
		m := a.Moves[index]
		if m.Action != "move" || !m.Alive || (m.Reason != "" && m.Reason != "wall" && m.Reason != "collision") {
			return end, false, false
		}
		clean = clean && m.Completed && m.Reason == ""
		end = m.Position
	}
	return end, clean, true
}

func nextObservation(a Arena, cmd Command, terrain map[Point]bool, memory *world) Arena {
	next := Arena{RoundID: a.RoundID, TurnNo: a.TurnNo + 1, Size: a.Size}
	occupied := map[Point]bool{}
	for _, m := range a.Mice {
		occupied[m.Position] = true
	}
	for _, m := range a.Mice {
		delete(occupied, m.Position)
		var route []Point
		for _, act := range cmd.Mice {
			if act.ID != m.ID {
				continue
			}
			if act.Heal > 0 {
				m.HP = min(100, m.HP+50*act.Heal)
				m.Pocket.Cheese -= act.Heal
			}
			if act.Facing != "" {
				m.Facing = act.Facing
			}
			route = act.Path
			if act.Target != "" {
				route = route[:len(route)-1]
			}
		}
		end := m.Position
		var steps int
		for _, pt := range route {
			wall, known := terrain[pt]
			if !known || wall {
				break
			}
			steps++
			if !occupied[pt] {
				prev := m.Position
				if steps > 1 {
					prev = route[steps-2]
				}
				m.Facing = headings[slices.Index(directions[:], pt.sub(prev))]
				end = pt
			}
		}
		m.Position = end
		occupied[end] = true
		if memory.tiles[memory.index(end)].loot&coin != 0 && m.Pocket.Coins < 5+2*m.Equipment.Belt {
			m.Pocket.Coins++
		}
		next.Cells = append(next.Cells, end)
		if end == memory.center {
			continue
		}
		next.Mice = append(next.Mice, m)
		for _, directionStep := range directions {
			if directionStep.add(direction(m.Facing)) == (Point{}) {
				continue
			}
			pos := end
			for distance := 1; distance <= 8; distance++ {
				pos = pos.add(directionStep)
				blocked, known := terrain[pos]
				if !known {
					break
				}
				if blocked {
					next.Walls = append(next.Walls, pos)
					break
				}
				// Preserve known pickups. No future loot observations are supplied.
				if memory.tiles[memory.index(pos)].terrain == unknown {
					next.Cells = append(next.Cells, pos)
				}
			}
		}
	}
	return next
}

func TestWindows(t *testing.T) {
	dir := os.Getenv("DATS_WINDOWS")
	if dir == "" {
		t.Skip("set DATS_WINDOWS to run the four-turn navigation check")
	}
	for _, greedy := range []bool{false, true} {
		var all, clean, loaded, recovery windowResult
		replayRounds(t, dir, func(frames []Arena) {
			terrain := map[Point]bool{}
			for _, a := range frames {
				for _, pt := range a.Cells {
					terrain[pt] = false
				}
				for _, pt := range a.Walls {
					terrain[pt] = true
				}
				for _, m := range a.Mice {
					terrain[m.Position] = false
				}
			}
			history := newWorld(frames[0])
			planner := NewPlanner()
			planner.ObserveOnly = true
			planner.Config.NoSearch = greedy
			planner.nodes = make([]node, len(history.tiles))
			scratch := make([]tile, len(history.tiles))
			for i, frame := range frames {
				if frame.TurnNo%windowTurns == 0 && i+windowTurns < len(frames) && frames[i+windowTurns].TurnNo == frame.TurnNo+windowTurns && len(frame.Mice) > 0 {
					planner.board = history
					copy(scratch, history.tiles)
					planner.board.tiles = scratch
					planner.board.queue = slices.Clone(history.queue)
					planner.board.ballHits = make(map[int]int)
					for idx, tick := range history.ballHits {
						planner.board.ballHits[idx] = tick
					}
					a := frame
					for turn := 0; turn < windowTurns; turn++ {
						cmd := planner.Plan(context.Background(), a)
						a = nextObservation(a, cmd, terrain, &planner.board)
					}
					for _, m := range frame.Mice {
						end, complete, ok := windowBaseline(frames[i:i+windowTurns+1], m.ID)
						if !ok {
							continue
						}
						planned := history.center
						for _, alt := range a.Mice {
							if alt.ID == m.ID {
								planned = alt.Position
							}
						}
						all.add(frame, m.Position, end, planned)
						// This signal is available before issuing the next order. The
						// "clean" subset below is only a retrospective diagnostic.
						if slices.ContainsFunc(frame.Moves, func(move Move) bool {
							return move.MouseID == m.ID && (move.Reason == "wall" || move.Reason == "collision")
						}) {
							recovery.add(frame, m.Position, end, planned)
						}
						if complete {
							clean.add(frame, m.Position, end, planned)
						}
						if m.Pocket.Coins > 0 {
							loaded.add(frame, m.Position, end, planned)
						}
					}
				}
				history.update(frame)
			}
		})
		if all.count == 0 {
			t.Fatal("no matched four-turn segments")
		}
		t.Logf("greedy=%v, all=%+v clean=%+v loaded=%+v afterBlock=%+v", greedy, all, clean, loaded, recovery)
	}
}
