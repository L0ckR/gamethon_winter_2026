package strategy

import (
	"context"
	"slices"
)

type Planner struct {
	Config Config
	// In shadow mode the recorded commands are from another policy.
	ObserveOnly bool
	board       world
	last        Command
	nodes       []node
	serial      int
	q           routeQueue
}

// Share exploration among the whole squad. Fixed scout slots are an
// experimental variant; they reduced deliveries under restricted vision.
func NewPlanner() *Planner { return &Planner{Config: Config{NoScout: true}} }

func (p *Planner) Plan(ctx context.Context, a Arena) Command {
	cmd := Command{RoundID: a.RoundID, TurnNo: a.TurnNo, Mice: []Action{}}
	if a.Size[0] < 1 || a.Size[1] < 1 || a.Size[0] > 2048 || a.Size[1] > 2048 {
		return cmd
	}
	if p.board.round != a.RoundID || p.board.size != a.Size || a.TurnNo < p.last.TurnNo {
		p.board = newWorld(a)
		p.nodes = make([]node, len(p.board.tiles))
		p.last = Command{}
	}
	for _, m := range a.Mice {
		if !p.board.contains(m.Position) {
			return cmd
		}
	}
	if !p.ObserveOnly {
		p.board.rememberExecution(a, p.last)
	}
	p.board.update(a)
	// Prioritize loaded mice when spending a bounded planning budget.
	mice := slices.Clone(a.Mice)
	slices.SortStableFunc(mice, func(x, y Mouse) int {
		if x.Pocket.Coins != y.Pocket.Coins {
			return y.Pocket.Coins - x.Pocket.Coins
		}
		return x.HP - y.HP
	})
	choices := make([][]option, len(mice))
	for i, m := range mice {
		s := search{mouse: m, speed: m.Speed, turn: a.TurnNo, start: p.board.index(m.Position)}
		s.scout = !p.Config.NoScout && i >= len(mice)-2 && m.Pocket.Coins == 0 && m.HP > 50
		if !p.Config.NoRisk {
			s.risk = int(p.board.risk(a, m) * 100)
		}
		idle := p.defend(s, a)
		if m.Speed > 0 && ctx.Err() == nil {
			if p.Config.NoSearch {
				choices[i] = p.greedy(s)
			} else {
				choices[i] = p.routes(ctx, s, a)
			}
		}
		if len(choices[i]) > 0 {
			best := choices[i][0]
			if len(best.action.Path) > 1 && best.action.Target == "" {
				shorter := best
				shorter.action.Path = shorter.action.Path[:len(shorter.action.Path)-1]
				shorter.end = shorter.action.Path[len(shorter.action.Path)-1]
				shorter.score -= 22
				if best.end == best.goal {
					shorter.score -= 40
				}
				choices[i] = append(choices[i], shorter)
			}
		}
		choices[i] = append(choices[i], idle)
	}
	cmd.Mice = p.coordinate(mice, choices)
	p.last = cmd
	return cmd
}

func (p *Planner) defend(s search, a Arena) option {
	m := s.mouse
	idle := option{action: Action{ID: m.ID}, end: m.Position, goal: m.Position, score: -10000}
	// Waiting at a safe spot beats running through a known ball or a fatal hatch.
	if m.Pocket.Cheese > 0 && (m.HP <= 50 || (m.HP <= 75 && (s.risk >= 10 || m.Pocket.Coins > 0))) {
		idle.action.Heal = 1
		idle.score = 175 + s.risk
		return idle
	}
	if m.ImmunityTurns != 0 || m.Equipment.Armor > 0 {
		return idle
	}
	for _, e := range a.Enemy {
		if e.DashCooldown > 0 || e.Position.distance(m.Position) > 12 {
			continue
		}
		d := direction(e.Facing)
		if d == (Point{}) || m.Position.sub(e.Position)[0]*d[0]+m.Position.sub(e.Position)[1]*d[1] < 0 {
			continue
		}
		if m.HP > 20 && m.HP <= 50 && direction(m.Facing) == d {
			for i, step := range directions {
				if step == (Point{-d[0], -d[1]}) {
					idle.action.Facing = headings[i]
					idle.score = 95
					return idle
				}
			}
		}
	}
	return idle
}

func (p *Planner) attacks(s search, a Arena) []option {
	m := s.mouse
	if m.DashCooldown != 0 || m.ImmunityTurns > 0 || m.Pocket.Coins > 1 || m.HP <= 30 {
		return nil
	}
	facing := direction(m.Facing)
	if facing == (Point{}) {
		return nil
	}
	var result []option
	for _, e := range a.Enemy {
		if e.ImmunityTurns > 0 || e.Equipment.Armor > 0 || !slices.Contains(e.SeenBy, m.ID) {
			continue
		}
		damage := 30
		if facing == direction(e.Facing) {
			damage = 50
		}
		if (Point{-facing[0], -facing[1]}) == direction(e.Facing) {
			damage = 20
		}
		if e.HP > damage {
			continue
		}
		end := e.Position.sub(facing)
		if !p.board.contains(end) {
			continue
		}
		i := p.board.index(end)
		n := p.nodes[i]
		if n.round != p.serial || p.board.tiles[i].terrain != floor {
			continue
		}
		reach := m.Speed + 3
		if n.steps > reach+3 || (n.steps > reach && m.Pocket.Cheese == 0) {
			continue
		}
		path := p.path(i)
		unsafe := false
		for _, point := range path {
			k := p.board.index(point)
			if p.stepCost(s, k, 1) != 10 {
				unsafe = true
				break
			}
		}
		if unsafe {
			continue
		}
		action := Action{ID: m.ID, Path: append(path, e.Position), Target: e.ID, Boost: n.steps > reach}
		result = append(result, option{action, end, e.Position, 52 + 8*e.Pocket.Coins, false})
	}
	return result
}

type joint struct {
	picks [8]int
	score int
}

func (p *Planner) coordinate(mice []Mouse, choices [][]option) []Action {
	width := 32
	if p.Config.NoBeam {
		width = 1
	}
	plans := []joint{{}}
	if len(mice) > len(plans[0].picks) {
		return nil
	}
	for i, options := range choices {
		next := make([]joint, 0, len(plans)*len(options))
		for _, plan := range plans {
			for j, opt := range options {
				score := plan.score + opt.score
				collision := false
				for k := 0; k < i; k++ {
					other := choices[k][plan.picks[k]]
					if opt.end == other.end {
						collision = true
						break
					}
					if opt.goal == other.goal {
						score -= 55
					}
					if opt.scout && other.scout && opt.goal.distance(other.goal) < 8 {
						score -= 32
					}
				}
				if collision {
					continue
				}
				// Reserve stationary positions for agents that have no safe route.
				for k := i + 1; k < len(mice); k++ {
					if opt.end == mice[k].Position && (len(choices[k]) == 1 || choices[k][len(choices[k])-1].action.Heal > 0) {
						collision = true
						break
					}
				}
				if collision {
					continue
				}
				candidate := plan
				candidate.picks[i] = j
				candidate.score = score
				next = append(next, candidate)
			}
		}
		if len(next) == 0 {
			return nil
		}
		slices.SortStableFunc(next, func(a, b joint) int { return b.score - a.score })
		plans = next[:min(width, len(next))]
	}
	actions := make([]Action, 0, len(mice))
	for i := range mice {
		act := choices[i][plans[0].picks[i]].action
		if act.Heal > 0 || len(act.Path) > 0 || act.Facing != "" {
			actions = append(actions, act)
		}
	}
	return actions
}
