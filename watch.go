package main

import (
	"context"
	"net/http"
	"sync"
	"time"
)

const (
	turnPeriod   = 1500 * time.Millisecond
	arenaTimeout = 2 * turnPeriod
	logInterval  = 15 * time.Second
	readSpacing  = 510 * time.Millisecond
)

// All readers in this process share one budget, including the localhost
// endpoints. Another bot using the same token has a separate process.
type readGate struct {
	mu   sync.Mutex
	next time.Time
}

func (g *readGate) pause(until time.Time) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if until.After(g.next) {
		g.next = until
	}
}

func (g *readGate) wait(ctx context.Context) bool {
	for ctx.Err() == nil {
		g.mu.Lock()
		delay := time.Until(g.next)
		if delay <= 0 {
			g.next = time.Now().Add(readSpacing)
			g.mu.Unlock()
			return true
		}
		g.mu.Unlock()
		timer := time.NewTimer(delay)
		select {
		case <-ctx.Done():
			timer.Stop()
			return false
		case <-timer.C:
		}
	}
	return false
}

type watchSchedule struct {
	arena, logs time.Time
	lastArena   time.Time
	pausedUntil time.Time
	inFlight    int
	logPending  bool
	rejections  int
}

func (s *watchSchedule) next() (string, time.Time) {
	if s.inFlight >= 2 {
		return "", time.Time{}
	}
	// Issue logs only in the gap between turns. Defer them if the arena is
	// still in flight; logs contain a rolling window of events.
	if !s.logPending && s.inFlight == 0 {
		at := s.lastArena.Add(turnPeriod / 2)
		if at.Before(s.logs) {
			at = s.logs
		}
		if at.Add(readSpacing).Before(s.arena) {
			return "/api/logs", at
		}
	}
	if s.pausedUntil.After(s.arena) {
		return "/api/arena", s.pausedUntil
	}
	return "/api/arena", s.arena
}

func (s *watchSchedule) start(path string, now time.Time) {
	if path == "/api/logs" {
		s.logPending = true
		s.logs = now.Add(logInterval)
		return
	}
	s.inFlight++
	s.lastArena = now
	// Schedule the following turn immediately. A slow response may still
	// complete and be archived, but it does not hold up the next turn.
	s.arena = now.Add(turnPeriod)
}

func (s *watchSchedule) finish(r capture, now time.Time) {
	if r.Path == "/api/logs" {
		s.logPending = false
	} else {
		s.inFlight--
	}
	if r.Status == http.StatusTooManyRequests || r.retryAfter > 0 {
		s.rejections = min(s.rejections+1, 4)
		delay := max(time.Second<<(s.rejections-1), r.retryAfter)
		if until := now.Add(delay); until.After(s.pausedUntil) {
			s.pausedUntil = until
		}
		s.logs = s.pausedUntil.Add(2 * logInterval)
		return
	}
	if r.Path != "/api/arena" || r.StartedAt.Before(s.lastArena) {
		return // old responses must not shift the new turn's schedule
	}
	if r.Status != http.StatusOK || r.Error != "" {
		if !r.Timeout && r.Status != 0 {
			s.arena = now.Add(5 * time.Second)
		}
		return
	}
	s.rejections = 0
	rtt := r.CompletedAt.Sub(r.StartedAt)
	if r.arenaTurn == nil || r.NextTurnIn <= 0 || r.NextTurnIn >= 5 || rtt > turnPeriod/2 {
		return
	}
	// nextTurnIn is sampled by the server before the response travels back.
	// Keep the previous cadence on outliers, and never catch up in bursts.
	target := r.CompletedAt.Add(time.Duration(r.NextTurnIn*float64(time.Second)) - rtt/2 + 50*time.Millisecond)
	if target.After(s.lastArena.Add(time.Second)) {
		s.arena = target
	}
}

func (g *gameClient) watch(ctx context.Context) {
	var workers sync.WaitGroup
	defer workers.Wait()
	results := make(chan capture, 3)
	now := time.Now()
	s := watchSchedule{arena: now, logs: now.Add(turnPeriod / 2)}
	for ctx.Err() == nil {
		path, at := s.next()
		var timer *time.Timer
		var wake <-chan time.Time
		if path != "" {
			timer = time.NewTimer(time.Until(at))
			wake = timer.C
		}
		select {
		case <-ctx.Done():
		case r := <-results:
			s.finish(r, time.Now())
		case <-wake:
			now = time.Now()
			if path == "/api/logs" && !now.Add(readSpacing).Before(s.arena) {
				s.logs = s.arena.Add(turnPeriod / 2)
				continue
			}
			s.start(path, now)
			workers.Add(1)
			go func() {
				defer workers.Done()
				timeout := 8 * time.Second
				if path == "/api/arena" {
					timeout = arenaTimeout
				}
				reqCtx, cancel := context.WithTimeout(ctx, timeout)
				defer cancel()
				results <- g.capture(reqCtx, path, "watcher")
			}()
		}
		if timer != nil {
			timer.Stop()
		}
	}
}
