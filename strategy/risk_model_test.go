package strategy

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"testing"
	"time"
)

type hatchKey struct {
	mouse string
	cell  Point
}

type turnKey struct {
	round string
	turn  int
}

// "trap" in moves can mean a rolling ball. Require a second source for
// fatal hatches, paired by mouse, exact cell, and event time. The watcher
// returns overlapping logs, so identical timestamps must count only once.
func hatchEvidence(t *testing.T, dir string, before time.Time) (map[turnKey]time.Time, map[hatchKey][]time.Time) {
	t.Helper()
	times := make(map[turnKey]time.Time)
	deaths := make(map[hatchKey][]time.Time)
	pattern := regexp.MustCompile(`^mouse (\S+) fell into a hatch at \[(\d+) (\d+)\] and died\b`)
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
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
			CompletedAt time.Time
			RoundID     string
			TurnNo      int
			Response    json.RawMessage
		}
		if err := json.Unmarshal(data, &record); err != nil {
			t.Fatal(err)
		}
		if record.HTTPStatus != 200 || (!before.IsZero() && !record.CompletedAt.Before(before)) {
			continue
		}
		switch record.Path {
		case "/api/arena":
			key := turnKey{record.RoundID, record.TurnNo}
			if _, found := times[key]; !found {
				times[key] = record.CompletedAt
			}
		case "/api/logs":
			var events []struct {
				Time    time.Time
				Message string
			}
			if err := json.Unmarshal(record.Response, &events); err != nil {
				t.Fatal(err)
			}
			for _, event := range events {
				fields := pattern.FindStringSubmatch(event.Message)
				if fields == nil {
					continue
				}
				x, _ := strconv.Atoi(fields[2])
				y, _ := strconv.Atoi(fields[3])
				key := hatchKey{fields[1], Point{x, y}}
				if !slices.Contains(deaths[key], event.Time) {
					deaths[key] = append(deaths[key], event.Time)
				}
			}
		}
	}
	return times, deaths
}

// Run with DATS_RISK_DIR=../game-data and optionally DATS_REPLAY_ROUND=id1,id2
// and DATS_BEFORE=2026-12-12T12:05:00Z to match the training cutoff.
// Compare one decision at a time. An alternative that avoids a historical
// hatch could still encounter another hazard or fail to evacuate.
func TestRiskReplay(t *testing.T) {
	dir := os.Getenv("DATS_RISK_DIR")
	if dir == "" {
		t.Skip("set DATS_RISK_DIR to an archive of game captures")
	}
	var before time.Time
	if value := os.Getenv("DATS_BEFORE"); value != "" {
		var err error
		before, err = time.Parse(time.RFC3339Nano, value)
		if err != nil {
			t.Fatal(err)
		}
	}
	times, hatches := hatchEvidence(t, dir, before)
	var rounds, pairs, lowHP, healed, proposedHeals int
	var loadedDeaths, loadedTrapDeaths, coins, loadedHatches, sameHatch int
	var fatalHatches, couldHeal, choseHeal, carrying, carryingHeal int
	replayRounds(t, dir, func(frames []Arena) {
		rounds++
		p := NewPlanner()
		p.ObserveOnly = true
		for i, a := range frames {
			cmd := p.Plan(context.Background(), a)
			if i+1 == len(frames) || frames[i+1].TurnNo != a.TurnNo+1 {
				continue
			}
			next := frames[i+1]
			stamp := times[turnKey{next.RoundID, next.TurnNo}]
			for _, actual := range next.Moves {
				index := slices.IndexFunc(a.Mice, func(m Mouse) bool { return m.ID == actual.MouseID })
				if index < 0 || actual.Action == "recall" || actual.Reason == "recalled" {
					continue
				}
				m := a.Mice[index]
				stillPresent := slices.ContainsFunc(next.Mice, func(x Mouse) bool { return x.ID == m.ID })
				if actual.Alive != stillPresent {
					continue
				}
				pairs++
				var proposed Action
				for _, act := range cmd.Mice {
					if act.ID == m.ID {
						proposed = act
					}
				}
				if !legalReplayAction(a, m, proposed) {
					t.Fatalf("invalid proposal at %s/%d", a.RoundID, a.TurnNo)
				}
				canHeal := m.HP > 0 && m.HP <= 50 && m.Pocket.Cheese > 0
				if canHeal {
					lowHP++
					if actual.Action == "heal" {
						healed++
					}
					if proposed.Heal > 0 {
						proposedHeals++
					}
				}
				if actual.Alive {
					continue
				}
				if m.Pocket.Coins > 0 {
					loadedDeaths++
					coins += m.Pocket.Coins
					if actual.Reason == "trap" {
						loadedTrapDeaths++
					}
				}
				if actual.Action != "move" || actual.Reason != "trap" || actual.Steps <= 0 || actual.Position == m.Position {
					continue
				}
				events := hatches[hatchKey{m.ID, actual.Position}]
				if !slices.ContainsFunc(events, func(event time.Time) bool {
					age := stamp.Sub(event)
					return age >= 0 && age <= 3*time.Second
				}) {
					continue
				}
				fatalHatches++
				if m.Pocket.Coins > 0 {
					loadedHatches++
					path := proposed.Path
					if proposed.Target != "" {
						path = path[:len(path)-1]
					}
					if slices.Contains(path, actual.Position) {
						sameHatch++
					}
				}
				if canHeal {
					couldHeal++
					if m.Pocket.Coins > 0 {
						carrying++
					}
					if proposed.Heal > 0 {
						choseHeal++
						if m.Pocket.Coins > 0 {
							carryingHeal++
						}
					}
				}
			}
		}
	})
	if pairs == 0 {
		t.Fatal("no consecutive turns with confirmed outcomes")
	}
	t.Logf("rounds=%d pairedMouseActions=%d HP<=50 with cheese=%d healed(actual/proposed)=%d/%d",
		rounds, pairs, lowHP, healed, proposedHeals)
	t.Logf("confirmed carrier deaths=%d coins carried=%d trap deaths=%d logged hatch deaths on move=%d proposed crossing same hatch=%d",
		loadedDeaths, coins, loadedTrapDeaths, loadedHatches, sameHatch)
	t.Logf("confirmed fatal hatch moves=%d low HP with cheese=%d proposed heal=%d subset with coins=%d proposed heal=%d",
		fatalHatches, couldHeal, choseHeal, carrying, carryingHeal)
}
