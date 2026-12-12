package strategy

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

// This is an open-loop replay. Each strategy sees the same sequence of real
// observations, even after it would have made different decisions. It cannot
// estimate the score, survival or the map that a different policy would see.
func TestReplayVariants(t *testing.T) {
	dir := os.Getenv("DATS_REPLAY_DIR")
	if dir == "" {
		t.Skip("set DATS_REPLAY_DIR to an archive of game captures")
	}
	configs := map[string]Config{
		"full":       {},
		"greedy":     {NoSearch: true},
		"no-prior":   {NoPrior: true},
		"no-scout":   {NoScout: true},
		"no-hazards": {NoHazards: true},
		"no-risk":    {NoRisk: true},
		"no-beam":    {NoBeam: true},
	}
	names := strings.Split(os.Getenv("DATS_REPLAY_VARIANTS"), ",")
	if names[0] == "" {
		names = []string{"full", "greedy", "no-prior", "no-scout", "no-hazards", "no-risk", "no-beam"}
	}
	results := make(map[string]*replayStats)
	for _, name := range names {
		if _, ok := configs[name]; !ok || results[name] != nil {
			t.Fatalf("unknown or duplicate replay variant %q", name)
		}
		results[name] = &replayStats{}
	}
	rounds := 0
	replayRounds(t, dir, func(frames []Arena) {
		rounds++
		// Held-out geometry is only used to check proposals after Plan.
		// Unknown tiles must not be credited as successful blind steps.
		terrain := make(map[Point]bool)
		for _, a := range frames {
			for _, cell := range a.Cells {
				terrain[cell] = false
			}
			for _, wall := range a.Walls {
				terrain[wall] = true
			}
		}
		for _, name := range names {
			p := NewPlanner()
			p.Config = configs[name]
			p.ObserveOnly = true
			stats := results[name]
			stats.extraCoins = make(map[Point]bool)
			stats.missedCoins = make(map[Point]bool)
			previousPairs := stats.pairs
			beforeActual, beforeProposed := stats.allActualProgress, stats.proposedProgress
			knownWalls := make(map[Point]bool)
			knownFloor := make(map[Point]bool)
			for i, a := range frames {
				for _, pt := range a.Cells {
					knownFloor[pt] = true
				}
				for _, wall := range a.Walls {
					knownWalls[wall] = true
				}
				start := time.Now()
				cmd := p.Plan(context.Background(), a)
				elapsed := time.Since(start)
				if len(a.Mice) == 0 {
					continue
				}
				stats.timings = append(stats.timings, elapsed)
				var nextFrame Arena
				if i+1 < len(frames) && frames[i+1].TurnNo == a.TurnNo+1 {
					nextFrame = frames[i+1]
				}
				stats.check(t, name, a, cmd, knownWalls, knownFloor, terrain, nextFrame)
			}
			if stats.pairs > previousPairs {
				stats.uniqueExtra += len(stats.extraCoins)
				stats.uniqueMissed += len(stats.missedCoins)
				stats.matchedRounds++
				recorded, proposed := stats.allActualProgress-beforeActual, stats.proposedProgress-beforeProposed
				if proposed > recorded {
					stats.improvedRounds++
				}
				if name == "full" || name == "no-scout" {
					t.Logf("%s pairs=%d recordedProgress=%.2f proposedProgressZeroFill=%.2f", frames[0].RoundID, stats.pairs-previousPairs, recorded, proposed)
				}
			}
		}
	})
	for _, name := range names {
		s := results[name]
		n := len(s.timings)
		if n == 0 {
			t.Fatal("no active turns in selected archive")
		}
		slices.Sort(s.timings)
		t.Logf("%s rounds=%d activeTurns=%d p50=%v p95=%v max=%v moves=%d dashes=%d heals=%d recalls=%d endpointConflicts=%d knownWallPaths=%d", name, rounds, n,
			s.timings[n/2], s.timings[(95*n-1)/100], s.timings[n-1], s.moves, s.dashes, s.heals, s.recalls, s.conflicts, s.knownWallPaths)
		t.Logf("%s allMouseTurns=%d staticMeanProgressRange=[%.3f,%.3f] cells per mouse-turn (unresolved tiles may truncate paths)",
			name, s.mouseTurns, s.minProgress/float64(s.mouseTurns), s.maxProgress/float64(s.mouseTurns))
		t.Logf("%s pairedMoves=%d actualWallStops=%d proposedPathsThroughWall=%d unresolvedPaths=%d clearPairs=%d visibleCoinEndpoints(actual/proposedOnClear)= %d/%d",
			name, s.pairs, s.actualWallStops, s.proposedWallPaths, s.unknownPaths, s.clearPairs, s.actualCoins, s.proposedCoins)
		t.Logf("%s radial progress in cells (actual/proposed): all pairs %.2f/%.2f (blocked and unknown proposals scored zero), clear pairs %.2f/%.2f, static proposed bounds on all pairs [%.2f,%.2f]",
			name, s.allActualProgress, s.proposedProgress, s.actualProgress, s.proposedProgress, s.pairedMin, s.pairedMax)
		t.Logf("%s higher zero-fill progress in %d/%d matched rounds. Carrying coins: %d pairs, %.2f/%.2f cells (actual/proposed, same zero-fill rule)",
			name, s.improvedRounds, s.matchedRounds, s.carrierPairs, s.carrierActual, s.carrierProposed)
		t.Logf("%s known before decision: %d paths. Completed live move and known proposed path: %d pairs, %.2f/%.2f cells (actual/proposed), better/equal/worse %d/%d/%d, visible coin endpoints %d/%d",
			name, s.known, s.clean, s.cleanActual, s.cleanProposed, s.better, s.clean-s.better-s.worse, s.worse, s.cleanCoinsActual, s.cleanCoinsProposed)
		t.Logf("%s distinct visible coin coordinates per round with no loss of center progress, only one squad ends on coin: recorded %d, proposed %d", name, s.uniqueMissed, s.uniqueExtra)
	}
}

func replayRounds(t *testing.T, dir string, evaluate func([]Arena)) {
	selected := strings.Split(os.Getenv("DATS_REPLAY_ROUND"), ",")
	bound := func(name string) time.Time {
		value := os.Getenv(name)
		if value == "" {
			return time.Time{}
		}
		limit, err := time.Parse(time.RFC3339Nano, value)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		return limit
	}
	after, before := bound("DATS_AFTER"), bound("DATS_BEFORE")
	// The watcher names files by UTC request start. Buffer one round at a time.
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	var frames []Arena
	for _, entry := range entries {
		if entry.IsDir() || filepath.Ext(entry.Name()) != ".json" {
			continue
		}
		data, err := os.ReadFile(filepath.Join(dir, entry.Name()))
		if err != nil {
			t.Fatal(err)
		}
		var record struct {
			Path        string
			HTTPStatus  int
			RoundID     string
			TurnNo      *int
			CompletedAt time.Time
			Response    json.RawMessage
		}
		if err := json.Unmarshal(data, &record); err != nil {
			t.Fatalf("%s: %v", entry.Name(), err)
		}
		if record.Path != "/api/arena" || record.HTTPStatus != 200 || record.RoundID == "" || record.TurnNo == nil {
			continue
		}
		if record.CompletedAt.Before(after) || (!before.IsZero() && !record.CompletedAt.Before(before)) {
			continue
		}
		if selected[0] != "" && !slices.Contains(selected, record.RoundID) {
			continue
		}
		if len(frames) > 0 {
			last := frames[len(frames)-1]
			if record.RoundID != last.RoundID {
				evaluate(frames)
				frames = nil
			} else if *record.TurnNo <= last.TurnNo {
				continue
			}
		}
		var a Arena
		if err := json.Unmarshal(record.Response, &a); err != nil {
			t.Fatalf("%s: %v", entry.Name(), err)
		}
		frames = append(frames, a)
	}
	if len(frames) > 0 {
		evaluate(frames)
	}
}

type replayStats struct {
	timings []time.Duration

	mouseTurns, moves, dashes, heals, recalls int
	conflicts, knownWallPaths                 int
	minProgress, maxProgress                  float64

	pairs, actualWallStops, proposedWallPaths, unknownPaths, clearPairs int
	actualCoins, proposedCoins                                          int
	actualProgress, proposedProgress, allActualProgress                 float64
	pairedMin, pairedMax                                                float64
	matchedRounds, improvedRounds, carrierPairs                         int
	carrierActual, carrierProposed                                      float64
	known, clean, better, worse, cleanCoinsActual, cleanCoinsProposed   int
	cleanActual, cleanProposed                                          float64
	extraCoins, missedCoins                                             map[Point]bool
	uniqueExtra, uniqueMissed                                           int
}

func (s *replayStats) check(t *testing.T, name string, a Arena, cmd Command, knownWalls, knownFloor, terrain map[Point]bool, nextFrame Arena) {
	t.Helper()
	if cmd.RoundID != a.RoundID || cmd.TurnNo != a.TurnNo {
		t.Fatalf("%s %s/%d stale command", name, a.RoundID, a.TurnNo)
	}
	s.mouseTurns += len(a.Mice)
	if cmd.Recall {
		if len(a.Mice) > 2 || len(cmd.Mice) > 0 {
			t.Fatalf("%s %s/%d invalid recall", name, a.RoundID, a.TurnNo)
		}
		s.recalls++
		return
	}
	actions := make(map[string]Action)
	for _, act := range cmd.Mice {
		if _, found := actions[act.ID]; found || !slices.ContainsFunc(a.Mice, func(m Mouse) bool { return m.ID == act.ID }) {
			t.Fatalf("%s %s/%d unknown or duplicate mouse", name, a.RoundID, a.TurnNo)
		}
		actions[act.ID] = act
	}
	ends := make(map[Point]bool)
	plannedEnds, recordedEnds := make(map[Point]bool), make(map[Point]bool)
	for _, m := range a.Mice {
		act := actions[m.ID]
		stop := len(act.Path)
		if act.Target != "" {
			stop--
		}
		end := m.Position
		if stop > 0 {
			end = act.Path[stop-1]
		}
		plannedEnds[end] = true
	}
	for _, move := range nextFrame.Moves {
		recordedEnds[move.Position] = true
	}
	for _, m := range nextFrame.Mice {
		recordedEnds[m.Position] = true
	}
	for _, m := range a.Mice {
		act := actions[m.ID]
		if !legalReplayAction(a, m, act) {
			t.Fatalf("%s %s/%d invalid action %+v for %+v", name, a.RoundID, a.TurnNo, act, m)
		}
		end := m.Position
		path := act.Path
		if act.Target != "" {
			path = path[:len(path)-1]
		}
		low, high := staticProgress(a.Size, m.Position, path, terrain)
		s.minProgress += low
		s.maxProgress += high
		switch {
		case act.Target != "":
			s.dashes++
			if len(act.Path) >= 2 {
				end = act.Path[len(act.Path)-2]
			}
		case len(act.Path) > 0:
			s.moves++
			end = act.Path[len(act.Path)-1]
			if slices.ContainsFunc(act.Path, func(pt Point) bool { return knownWalls[pt] }) {
				s.knownWallPaths++
			}
			for _, move := range nextFrame.Moves {
				if move.MouseID == m.ID && move.Action == "move" {
					s.pairedMin += low
					s.pairedMax += high
					s.compare(a, m, act.Path, move, terrain, knownFloor, plannedEnds, recordedEnds)
					break
				}
			}
		case act.Heal > 0:
			s.heals++
		}
		if ends[end] {
			s.conflicts++
		}
		ends[end] = true
	}
}

func legalReplayAction(a Arena, m Mouse, act Action) bool {
	directions := map[string]Point{"left": {-1, 0}, "right": {1, 0}, "up": {0, -1}, "down": {0, 1}}
	if act.Heal != 0 {
		return act.Heal > 0 && act.Heal <= m.Pocket.Cheese && len(act.Path) == 0 && act.Facing == "" && act.Target == "" && !act.Boost
	}
	if act.Facing != "" {
		_, ok := directions[act.Facing]
		return ok && len(act.Path) == 0 && act.Target == "" && !act.Boost
	}
	prev := m.Position
	for _, pt := range act.Path {
		dx, dy := pt[0]-prev[0], pt[1]-prev[1]
		if dx*dx+dy*dy != 1 || pt[0] < 0 || pt[1] < 0 || pt[0] >= a.Size[0] || pt[1] >= a.Size[1] {
			return false
		}
		prev = pt
	}
	if act.Target == "" {
		return len(act.Path) <= m.Speed && !act.Boost
	}
	if len(act.Path) == 0 || m.DashCooldown != 0 || (act.Boost && m.Pocket.Cheese < 1) {
		return false
	}
	// Reported speed already includes boots. The final target is not a step.
	dashLimit := m.Speed + 3
	if act.Boost {
		dashLimit += 3
	}
	if len(act.Path)-1 > dashLimit {
		return false
	}
	origin := m.Position
	if len(act.Path) > 1 {
		origin = act.Path[len(act.Path)-2]
	}
	aim := Point{prev[0] - origin[0], prev[1] - origin[1]}
	return aim == directions[m.Facing] && slices.ContainsFunc(a.Enemy, func(e Mouse) bool {
		return e.ID == act.Target && e.Position == prev && slices.Contains(e.SeenBy, m.ID)
	})
}

func replayRadius(size, p Point) float64 {
	return math.Hypot(float64(p[0]-size[0]/2), float64(p[1]-size[1]/2))
}

// Each unseen tile may stop the route at the previous cell. Keep both
// extremes, since a detour can initially travel away from the center.
func staticProgress(size, start Point, path []Point, terrain map[Point]bool) (float64, float64) {
	initial := replayRadius(size, start)
	low, high := math.Inf(1), math.Inf(-1)
	at := start
	for _, step := range path {
		wall, seen := terrain[step]
		if wall {
			break
		}
		if !seen {
			gain := initial - replayRadius(size, at)
			low, high = min(low, gain), max(high, gain)
		}
		at = step
	}
	gain := initial - replayRadius(size, at)
	return min(low, gain), max(high, gain)
}

// All matched ordinary moves contribute their recorded displacement.
// Charging zero for a blocked or unresolved proposal is a heuristic, not
// a mathematical lower bound. Even clear paths can meet rivals or traps.
func (s *replayStats) compare(a Arena, m Mouse, path []Point, actual Move, terrain, knownFloor, plannedEnds, recordedEnds map[Point]bool) {
	s.pairs++
	start := replayRadius(a.Size, m.Position)
	actualGain := start - replayRadius(a.Size, actual.Position)
	s.allActualProgress += actualGain
	if m.Pocket.Coins > 0 {
		s.carrierPairs++
		s.carrierActual += actualGain
	}
	// Visible coin endpoints measure opportunities, not pickups or deposits.
	canCollect := m.Pocket.Coins < 5+2*min(m.Equipment.Belt, 1)
	if canCollect && slices.Contains(a.Coins, actual.Position) {
		s.actualCoins++
	}
	if actual.Reason == "wall" {
		s.actualWallStops++
	}
	unknown := false
	for _, pt := range path {
		wall, ok := terrain[pt]
		if wall {
			s.proposedWallPaths++
			return
		}
		unknown = unknown || !ok
	}
	if unknown {
		s.unknownPaths++
		return
	}
	dest := path[len(path)-1]
	if canCollect && slices.Contains(a.Coins, dest) {
		s.proposedCoins++
	}
	s.clearPairs++
	s.actualProgress += actualGain
	gain := start - replayRadius(a.Size, dest)
	s.proposedProgress += gain
	// Sensitivity check: exclude every interrupted baseline action and
	// every new route that relied on information unavailable at decision time.
	if !slices.ContainsFunc(path, func(pt Point) bool { return !knownFloor[pt] }) {
		s.known++
		if actual.Completed && actual.Alive && actual.Reason == "" {
			s.clean++
			s.cleanActual += actualGain
			s.cleanProposed += gain
			if gain > actualGain {
				s.better++
			}
			if gain < actualGain {
				s.worse++
			}
			if canCollect && slices.Contains(a.Coins, actual.Position) {
				s.cleanCoinsActual++
				if actualGain >= gain && !plannedEnds[actual.Position] && !slices.Contains(a.Coins, dest) {
					s.missedCoins[actual.Position] = true
				}
			}
			if canCollect && slices.Contains(a.Coins, dest) {
				s.cleanCoinsProposed++
				if gain >= actualGain && !recordedEnds[dest] && !slices.Contains(a.Coins, actual.Position) {
					s.extraCoins[dest] = true
				}
			}
		}
	}
	if m.Pocket.Coins > 0 {
		s.carrierProposed += gain
	}
}
