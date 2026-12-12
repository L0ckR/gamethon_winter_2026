package strategy

import (
	"container/heap"
	"context"
	"math"
	"slices"
)

type node struct {
	round int
	cost  int
	prev  int
	steps int
	end   int
}

type visit struct{ i, cost int }
type routeQueue []visit

func (q routeQueue) Len() int           { return len(q) }
func (q routeQueue) Less(i, j int) bool { return q[i].cost < q[j].cost }
func (q routeQueue) Swap(i, j int)      { q[i], q[j] = q[j], q[i] }
func (q *routeQueue) Push(x any)        { *q = append(*q, x.(visit)) }
func (q *routeQueue) Pop() any {
	last := len(*q) - 1
	v := (*q)[last]
	*q = (*q)[:last]
	return v
}

type option struct {
	action    Action
	end, goal Point
	score     int
	scout     bool
}

type search struct {
	mouse Mouse
	scout bool
	risk  int
	speed int
	turn  int
	start int
}

func (p *Planner) stepCost(s search, i, depth int) int {
	t := p.board.tiles[i]
	cost := 10
	if !s.scout && !t.crossed && s.mouse.Pocket.Coins > 0 {
		cost += 1 + s.risk/25
	}
	if p.Config.NoHazards {
		return cost
	}
	arrival := s.turn + (depth-1)/s.speed
	if hit, ok := p.board.ballHits[i]; ok && hit == arrival {
		if depth <= s.speed {
			return -1
		}
		cost += 60
	}
	if t.armedAt > 0 && int(t.armedAt) <= arrival {
		if s.mouse.HP <= 50 && s.mouse.Equipment.Cap == 0 {
			return -1
		}
		cost += 80
	}
	if int(t.armedAt) == arrival+1 && depth%s.speed == 0 {
		cost += 75
	}
	return cost
}

func (p *Planner) reward(s search, t tile, depth int) int {
	m := s.mouse
	if t.loot == 0 || s.turn-int(t.lootSeen) > 35 {
		return 0
	}
	value := 0
	if t.loot&coin != 0 && m.Pocket.Coins < 5+2*m.Equipment.Belt {
		value += 165
	}
	if t.loot&cheese != 0 && m.Pocket.Cheese == 0 {
		value += 54 + s.risk
	}
	if t.loot&capItem != 0 && m.Equipment.Cap == 0 {
		value += 75
	}
	if t.loot&boots != 0 && m.Equipment.Boots == 0 {
		value += 65
	}
	if t.loot&belt != 0 && m.Equipment.Belt == 0 {
		value += 32
	}
	if t.loot&armor != 0 && m.Equipment.Armor == 0 {
		value += 22
	}
	if t.loot == bag && t.visits == 0 {
		value += 50
	}
	if depth > s.speed {
		value = value * 2 / 3
	}
	if s.scout {
		value = value * 2 / 3
	}
	return max(0, value-3*(s.turn-int(t.lootSeen)))
}

// Score a waypoint by cost to get there and estimated cost from there to the exit.
// If the exit is connected, use actual corridor distances instead of Manhattan distance.
func (p *Planner) waypoint(s search, i int) (int, bool) {
	w := &p.board
	n := p.nodes[i]
	pos := w.point(i)
	t := w.tiles[i]
	loot := p.reward(s, t, n.steps)
	fromExit := w.tiles[s.start].exit
	gain := s.mouse.Position.distance(w.center) - pos.distance(w.center)
	score := 0
	if fromExit != 0 && t.exit != 0 {
		if n.steps > s.speed && loot == 0 {
			return 0, false
		}
		gain = int(fromExit - t.exit)
		if pos == w.center {
			score += 300 + 15*s.mouse.Pocket.Coins
		}
	} else {
		// Prefer measurable progress through a known corridor. A frontier
		// remains eligible even when reaching it requires backtracking.
		if loot == 0 && t.terrain != unknown {
			return 0, false
		}
		at := w.point(n.end)
		if w.tiles[n.end].terrain == unknown && n.steps > 1 {
			at = w.point(n.prev)
		}
		before := s.mouse.Position.sub(w.center)
		after := at.sub(w.center)
		radialGain := math.Hypot(float64(before[0]), float64(before[1])) -
			math.Hypot(float64(after[0]), float64(after[1]))
		score += int(math.Round(radialGain * 10))
	}
	if t.terrain == unknown {
		if !p.Config.NoPrior {
			score -= w.wallPercent(pos) / 2
		}
		if !s.scout {
			score -= 12 + s.risk/3
		}
	}
	score += 13*gain - n.cost + loot + 2*min(n.steps, s.speed)
	// Avoid chaining many unrelated scouting decisions onto the same first move.
	if n.steps > s.speed {
		score -= 5 * (n.steps - s.speed)
	}
	if t.visits > 0 {
		score -= min(25, int(t.visits)*6)
	}
	end := w.tiles[n.end]
	if end.lastVisit > 0 && s.turn+1-int(end.lastVisit) < 5 {
		score -= 25
	}
	if end.armedAt > 0 && int(end.armedAt) == s.turn+1 && !p.Config.NoHazards {
		score -= 180
	}
	return score, true
}

func (p *Planner) path(end int) []Point {
	path := make([]Point, p.nodes[end].steps)
	for i := len(path) - 1; i >= 0; i-- {
		path[i] = p.board.point(end)
		end = p.nodes[end].prev
	}
	return path
}

type waypoint struct{ cell, score int }

func (p *Planner) routes(ctx context.Context, s search, a Arena) []option {
	w := &p.board
	p.serial++
	p.nodes[s.start] = node{round: p.serial, prev: s.start, end: s.start}
	p.q = append(p.q[:0], visit{s.start, 0})
	best := make(map[int]waypoint)
	startExit := w.tiles[s.start].exit
	for scanned := 0; len(p.q) > 0 && scanned < 2200; scanned++ {
		if scanned%64 == 0 && ctx.Err() != nil {
			break
		}
		item := heap.Pop(&p.q).(visit)
		i := item.i
		n := p.nodes[i]
		if n.cost != item.cost {
			continue
		}
		t := w.tiles[i]
		if i != s.start {
			if score, ok := p.waypoint(s, i); ok {
				if old, found := best[n.end]; !found || score > old.score {
					best[n.end] = waypoint{i, score}
				}
			}
		}
		if t.terrain == unknown || (startExit > 0 && n.steps >= max(16, 2*s.speed)) {
			continue
		}
		for _, off := range w.offsets {
			next := i + off
			cell := w.tiles[next]
			if cell.terrain == wall || (cell.terrain == unknown && startExit > 0) {
				continue
			}
			other := &p.nodes[next]
			if other.round == p.serial && other.cost <= n.cost+10 {
				continue
			}
			depth := n.steps + 1
			step := p.stepCost(s, next, depth)
			if step < 0 {
				continue
			}
			cost := n.cost + step
			if other.round == p.serial && other.cost <= cost {
				continue
			}
			end := n.end
			if depth <= s.speed {
				end = next
			}
			*other = node{round: p.serial, prev: i, steps: depth, cost: cost, end: end}
			heap.Push(&p.q, visit{next, cost})
		}
	}
	// Keep a small, deterministic set of distinct first-turn destinations.
	candidates := make([]waypoint, 0, len(best))
	for _, r := range best {
		candidates = append(candidates, r)
	}
	slices.SortFunc(candidates, func(x, y waypoint) int {
		if x.score != y.score {
			return y.score - x.score
		}
		return x.cell - y.cell
	})
	options := make([]option, 0, 14)
	for _, r := range candidates[:min(9, len(candidates))] {
		n := p.nodes[r.cell]
		path := p.path(n.end)
		if len(path) == 0 {
			continue
		}
		// Approach a frontier from its visible side. Only extend a multi-step
		// path into fog when the scout has a reliable corridor prediction.
		if len(path) > 1 && w.tiles[n.end].terrain == unknown &&
			(!s.scout || p.Config.NoPrior || w.wallPercent(w.point(n.end)) > 8) {
			path = path[:len(path)-1]
		}
		end := path[len(path)-1]
		score := r.score
		if w.tiles[w.index(end)].terrain == unknown {
			score -= 14
		}
		for _, e := range a.Enemy {
			if e.Position == end {
				score -= 65
			}
			if s.mouse.ImmunityTurns == 0 && e.DashCooldown <= 1 && e.Position.distance(end) <= 12 {
				score -= min(32, 6+3*s.mouse.Pocket.Coins+s.risk/3)
			}
		}
		options = append(options, option{Action{ID: s.mouse.ID, Path: path}, end, w.point(r.cell), score, s.scout})
	}
	return append(options, p.attacks(s, a)...)
}

// Greedy control used by the offline evaluation.
func (p *Planner) greedy(s search) []option {
	from := s.mouse.Position
	var path []Point
	for k := 1; k <= s.speed; k++ {
		best := from
		score := int(^uint(0) >> 1)
		for _, d := range directions {
			x := from.add(d)
			if x == s.mouse.Position || slices.Contains(path, x) {
				continue
			}
			i := p.board.index(x)
			t := p.board.tiles[i]
			if t.terrain == wall || p.stepCost(s, i, k) < 0 {
				continue
			}
			value := x.distance(p.board.center)*10 - p.reward(s, t, k)
			if value < score {
				score = value
				best = x
			}
		}
		if best == from {
			break
		}
		path = append(path, best)
		from = best
		t := p.board.tiles[p.board.index(best)]
		if best == p.board.center || t.terrain == unknown || p.reward(s, t, k) > 0 {
			break
		}
	}
	if len(path) == 0 {
		return nil
	}
	return []option{{Action{ID: s.mouse.ID, Path: path}, from, from, 50, s.scout}}
}
