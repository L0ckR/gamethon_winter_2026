
type ballLane struct {
    low, high, stride int
}

type ballAnchor struct {
    position, direction, turn int
}

func (w *world) ballLaneAt(b Trap) (ballLane, bool) {
    d := direction(b.Facing)
    stride := 1
    if d[1] != 0 { stride = w.stride }
    if d == (Point{}) || !w.contains(b.Position) { return ballLane{}, false }
    i := w.index(b.Position)
    if w.tiles[i].terrain != floor { return ballLane{}, false }
    low, high := i, i
    for w.tiles[low-stride].terrain == floor { low -= stride }
    for w.tiles[high+stride].terrain == floor { high += stride }
    bounded := high > low && w.tiles[low-stride].terrain == wall && w.tiles[high+stride].terrain == wall
    return ballLane{low, high, stride}, bounded
}

func (lane ballLane) cell(anchor ballAnchor, turn, offset int) int {
    width := (lane.high-lane.low)/lane.stride
    start := (anchor.position-lane.low)/lane.stride
    phase := (anchor.direction*start + 6*(turn-anchor.turn) + offset) % (2*width)
    if phase < 0 { phase += 2*width }
    return lane.low + min(phase, 2*width-phase)*lane.stride
}

func (w *world) rememberBallLanes(a Arena) {
    if w.ballAnchors == nil { w.ballAnchors = make(map[ballLane]ballAnchor) }
    if len(w.ballAnchors) == 0 && len(a.Traps) == 0 { return }
    visible := make(map[int]bool,len(a.Cells))
    for _, pt := range a.Cells {
        if w.contains(pt) { visible[w.index(pt)] = true }
    }
    observed := make(map[ballLane]bool)
    for _, b := range a.Traps {
        if b.Type != "ball" { continue }
        lane, ok := w.ballLaneAt(b)
        if !ok { continue }
        if observed[lane] || (b.Active != nil && !*b.Active) {
            delete(w.ballAnchors,lane)
        } else {
            d := direction(b.Facing)
            w.ballAnchors[lane] = ballAnchor{w.index(b.Position), d[0]+d[1], a.TurnNo}
        }
        observed[lane] = true
    }
    for lane, anchor := range w.ballAnchors {
        if !observed[lane] && visible[lane.cell(anchor,a.TurnNo,0)] {
            delete(w.ballAnchors,lane)
            continue
        }
        for step:=0;step<=6;step++ {
            w.ballHits[lane.cell(anchor,a.TurnNo,step)] = a.TurnNo
        }
    }
}
