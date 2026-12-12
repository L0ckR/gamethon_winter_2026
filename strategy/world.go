package strategy

import (
	"math"
)

const (
	unknown = 0
	floor   = 1
	wall    = -1
)

var directions = [...]Point{{0, -1}, {1, 0}, {0, 1}, {-1, 0}}
var headings = [...]string{"up", "right", "down", "left"}

func direction(facing string) Point {
	for i, name := range headings {
		if facing == name {
			return directions[i]
		}
	}
	return Point{}
}

func (a Point) add(b Point) Point { return Point{a[0] + b[0], a[1] + b[1]} }
func (a Point) sub(b Point) Point { return Point{a[0] - b[0], a[1] - b[1]} }
func (a Point) distance(b Point) int {
	d := a.sub(b)
	return max(d[0], -d[0]) + max(d[1], -d[1])
}

type item uint8

const (
	coin item = 1 << iota
	cheese
	boots
	belt
	capItem
	armor
	bag
)

type tile struct {
	terrain   int8
	loot      item
	crossed   bool
	visits    uint8
	lastVisit int32
	lootSeen  int32
	armedAt   int32
	// The precomputed center field is 1 at the exit and zero if unreachable.
	exit int32
}

type world struct {
	round        string
	size, center Point
	stride       int
	tiles        []tile
	queue        []int
	offsets      [4]int
	ballHits     map[int]int
	phaseStats   [3][2]int
}

func (w *world) index(pt Point) int { return (pt[1]+1)*w.stride + pt[0] + 1 }
func (w *world) point(i int) Point  { return Point{i%w.stride - 1, i/w.stride - 1} }
func (w *world) contains(pt Point) bool {
	return pt[0] >= 0 && pt[1] >= 0 && pt[0] < w.size[0] && pt[1] < w.size[1]
}

func newWorld(a Arena) world {
	stride := a.Size[0] + 2
	w := world{round: a.RoundID, size: a.Size, center: Point{a.Size[0] / 2, a.Size[1] / 2},
		stride: stride, tiles: make([]tile, stride*(a.Size[1]+2)), offsets: [4]int{-stride, 1, stride, -1}, ballHits: make(map[int]int)}
	// A one-cell border keeps four-neighbour searches inside the array.
	for i := 0; i < stride; i++ {
		w.tiles[i].terrain = wall
		w.tiles[len(w.tiles)-1-i].terrain = wall
	}
	for i := 0; i < len(w.tiles); i += stride {
		w.tiles[i].terrain = wall
		w.tiles[i+stride-1].terrain = wall
	}
	return w
}

func (w *world) phase(p Point) int {
	block := 0
	for i, v := range p {
		if (v-w.center[i])&3 >= 2 {
			block++
		}
	}
	return block
}

func (w *world) interior(p Point) bool {
	d := p.sub(w.center)
	radius := min(w.center[0], w.center[1]) - 50
	return radius > 0 && d[0]*d[0]+d[1]*d[1] <= radius*radius
}

// The modulo-four structure was measured only on the 823x823 levels.
// Use a small pseudocount so the map's own observations can override it.
func (w *world) wallPercent(p Point) int {
	if !w.interior(p) {
		return 35
	}
	phase := w.phase(p)
	seen := w.phaseStats[phase]
	prior := 35
	if w.size == (Point{823, 823}) {
		prior = [3]int{1, 31, 83}[phase]
	}
	return (prior*32 + 100*seen[1]) / (32 + seen[0])
}

func (w *world) reveal(p Point, terrain int8) {
	if !w.contains(p) {
		return
	}
	t := &w.tiles[w.index(p)]
	if t.terrain == unknown && w.interior(p) {
		count := &w.phaseStats[w.phase(p)]
		count[0]++
		if terrain == wall {
			count[1]++
		}
	}
	t.terrain = terrain
	t.loot = 0
}

func (w *world) rememberExecution(a Arena, prev Command) {
	// Only infer a traversed prefix when this planner issued a matching command.
	if prev.RoundID != a.RoundID || prev.TurnNo+1 != a.TurnNo {
		return
	}
	for _, move := range a.Moves {
		if move.Action != "move" || move.Reason == "teleport" {
			continue
		}
		for _, cmd := range prev.Mice {
			if cmd.ID != move.MouseID || cmd.Target != "" || len(cmd.Path) != move.Requested || move.Steps < 0 || move.Steps > len(cmd.Path) {
				continue
			}
			if move.Steps > 0 && cmd.Path[move.Steps-1] != move.Position {
				continue
			}
			for _, pt := range cmd.Path[:move.Steps] {
				if w.contains(pt) {
					t := &w.tiles[w.index(pt)]
					t.crossed = true
					t.terrain = floor
				}
			}
			if move.Steps < len(cmd.Path) && (move.Reason == "wall" || move.Reason == "border") {
				w.reveal(cmd.Path[move.Steps], wall)
			}
		}
	}
}

func (w *world) update(a Arena) {
	for _, p := range a.Cells {
		w.reveal(p, floor)
	}
	for _, p := range a.Walls {
		w.reveal(p, wall)
	}
	for _, m := range a.Mice {
		t := &w.tiles[w.index(m.Position)]
		t.terrain = floor
		t.visits = min(254, t.visits) + 1
		t.lastVisit = int32(a.TurnNo + 1)
	}
	for _, move := range a.Moves {
		if move.Reason == "trap" && w.contains(move.Position) {
			w.tiles[w.index(move.Position)].armedAt = int32(a.TurnNo + 5)
		}
	}
	for _, e := range a.TrapEvents {
		if (e.Type == "hatch" || e.Type == "teleport") && w.contains(e.Position) {
			w.tiles[w.index(e.Position)].armedAt = int32(a.TurnNo + 5)
		}
	}
	addLoot := func(p Point, k item) {
		if !w.contains(p) {
			return
		}
		t := &w.tiles[w.index(p)]
		if t.terrain == wall {
			return
		}
		t.terrain = floor
		t.loot |= k
		t.lootSeen = int32(a.TurnNo)
	}
	for _, set := range []struct {
		positions []Point
		kind      item
	}{
		{a.Coins, coin}, {a.Cheese, cheese}, {a.Boots, boots}, {a.Belts, belt}, {a.Caps, capItem}, {a.Armors, armor},
	} {
		for _, p := range set.positions {
			addLoot(p, set.kind)
		}
	}
	for _, b := range a.Bags {
		contents := bag
		if b.Coins > 0 {
			contents |= coin
		}
		if b.Cheese > 0 {
			contents |= cheese
		}
		if b.Cap > 0 {
			contents |= capItem
		}
		if b.Belt > 0 {
			contents |= belt
		}
		if b.Boots > 0 {
			contents |= boots
		}
		if b.Armor > 0 {
			contents |= armor
		}
		addLoot(b.Position, contents)
	}
	w.predictBalls(a)
	w.exitDistances()
}

func (w *world) predictBalls(a Arena) {
	for i, t := range w.ballHits {
		if t < a.TurnNo {
			delete(w.ballHits, i)
		}
	}
	for _, b := range a.Traps {
		if b.Type != "ball" || (b.Active != nil && !*b.Active) || !w.contains(b.Position) {
			continue
		}
		p, step := b.Position, direction(b.Facing)
		for n := 0; n <= 12; n++ {
			turn := a.TurnNo
			if n > 6 {
				turn++
			}
			k := w.index(p)
			if old, ok := w.ballHits[k]; !ok || old > turn {
				w.ballHits[k] = turn
			}
			next := p.add(step)
			if !w.contains(next) || w.tiles[w.index(next)].terrain == wall {
				step = Point{-step[0], -step[1]}
				next = p.add(step)
				if !w.contains(next) || w.tiles[w.index(next)].terrain == wall {
					break
				}
			}
			p = next
		}
	}
}

func (w *world) exitDistances() {
	for _, i := range w.queue {
		w.tiles[i].exit = 0
	}
	w.queue = w.queue[:0]
	start := w.index(w.center)
	if w.tiles[start].terrain != floor {
		return
	}
	w.tiles[start].exit = 1
	w.queue = append(w.queue, start)
	for head := 0; head < len(w.queue); head++ {
		i := w.queue[head]
		for _, off := range w.offsets {
			n := i + off
			if w.tiles[n].terrain == floor && w.tiles[n].exit == 0 {
				w.tiles[n].exit = w.tiles[i].exit + 1
				w.queue = append(w.queue, n)
			}
		}
	}
}

func (w *world) risk(a Arena, m Mouse) float64 {
	d := m.Position.sub(w.center)
	f := riskFeatures{
		HP: float64(m.HP), Cheese: float64(m.Pocket.Cheese), Coins: float64(m.Pocket.Coins),
		Cap: float64(min(m.Equipment.Cap, 1)), Armor: float64(min(m.Equipment.Armor, 1)),
		Speed: float64(m.Speed), Immunity: float64(m.ImmunityTurns),
		Radius: math.Hypot(float64(d[0]), float64(d[1])) / float64(max(w.center[0], 1)),
	}
	for _, e := range a.Enemy {
		if m.Position.distance(e.Position) <= 12 {
			f.Enemies++
		}
	}
	for _, b := range a.Traps {
		if b.Type == "ball" && m.Position.distance(b.Position) <= 12 {
			f.Balls++
		}
	}
	return riskEstimate(f)
}
