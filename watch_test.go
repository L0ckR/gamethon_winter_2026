package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestTurnTiming(t *testing.T) {
	start := time.Unix(50, 0)
	s := watchSchedule{arena: start, logs: start.Add(turnPeriod / 2)}
	s.start("/api/arena", start)
	completed := start.Add(340 * time.Millisecond)
	s.finish(capture{Path: "/api/arena", StartedAt: start, CompletedAt: completed, Status: 200,
		arenaTurn: &arenaTurn{NextTurnIn: 1.10}}, completed)
	want := start.Add(1320 * time.Millisecond)
	if !s.arena.Equal(want) {
		t.Fatalf("expected next turn at %s, got %s", want, s.arena)
	}
	path, at := s.next()
	if path != "/api/logs" || at.Sub(start) < readSpacing || want.Sub(at) < readSpacing {
		t.Fatalf("unsafe log slot: %v %v", path, at)
	}
	s.start(path, at)
	s.finish(capture{Path: path, Status: 429, retryAfter: 4 * time.Second}, at)
	path, until := s.next()
	if path != "/api/arena" || until.Before(at.Add(4*time.Second)) {
		t.Fatalf("ignored cooldown from logs: %s %s", path, until)
	}
}

func TestLateResponseCannotRewindSchedule(t *testing.T) {
	start := time.Unix(50, 0)
	var s watchSchedule
	s.start("/api/arena", start)
	s.start("/api/arena", start.Add(turnPeriod))
	if path, _ := s.next(); path != "" {
		t.Fatal("more than two arena reads allowed")
	}
	first := capture{Path: "/api/arena", StartedAt: start, Status: 200, CompletedAt: start.Add(2 * time.Second), arenaTurn: &arenaTurn{NextTurnIn: 1.4}}
	s.finish(first, first.CompletedAt)
	if !s.arena.Equal(start.Add(2 * turnPeriod)) {
		t.Fatal("late response moved the next read")
	}
	s.finish(capture{Path: "/api/arena", StartedAt: start.Add(turnPeriod), Timeout: true, Error: "timeout"}, start.Add(3*turnPeriod))
	if s.arena.After(start.Add(3 * turnPeriod)) {
		t.Fatal("timeout added another wait")
	}
}

type mockTransport func(*http.Request) (*http.Response, error)

func (f mockTransport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestRateLimitSharedAcrossReaders(t *testing.T) {
	calls := 0
	g := gameClient{archiveDir: t.TempDir(), http: &http.Client{Transport: mockTransport(func(r *http.Request) (*http.Response, error) {
		calls++
		return &http.Response{StatusCode: 429, Header: http.Header{"Retry-After": {"6"}},
			Body: io.NopCloser(strings.NewReader(`{"errCode":24}`)), Request: r}, nil
	})}}
	r := g.capture(context.Background(), "/api/logs", "watcher")
	if r.Status != 429 || r.RetryMS != 6000 || g.gate.next.Before(r.StartedAt.Add(6*time.Second)) {
		t.Fatal("missing server cooldown")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Millisecond)
	defer cancel()
	blocked := g.capture(ctx, "/api/arena", "http")
	if calls != 1 || !blocked.Timeout {
		t.Fatal("local reader bypassed watcher cooldown")
	}
}

func TestRepeatedRateLimit(t *testing.T) {
	now := time.Unix(100, 0)
	s := watchSchedule{arena: now, logs: now.Add(turnPeriod / 2)}
	for _, seconds := range []int{1, 2, 4, 8, 8} {
		s.start("/api/arena", now)
		s.finish(capture{Path: "/api/arena", Status: 429}, now)
		path, at := s.next()
		if path != "/api/arena" || at.Sub(now) != max(turnPeriod, time.Duration(seconds)*time.Second) {
			t.Fatalf("unexpected cooldown after 429: %s %s", path, at.Sub(now))
		}
		now = at
	}
	s.start("/api/arena", now)
	s.finish(capture{Path: "/api/arena", Status: 200, StartedAt: now, CompletedAt: now}, now)
	if s.rejections != 0 {
		t.Fatal("successful response did not reset backoff")
	}
}

// Simulate a network stall. The second turn must be collected while the first
// is outstanding. The fake transport has no path to a real game server.
func TestStalledTurn(t *testing.T) {
	var calls atomic.Int32
	second := make(chan struct{})
	dir := t.TempDir()
	g := gameClient{archiveDir: dir, token: "dummy-test-token", http: &http.Client{Transport: mockTransport(func(r *http.Request) (*http.Response, error) {
		if r.Method != "GET" || r.URL.Path != "/api/arena" {
			t.Errorf("unexpected request %s %s", r.Method, r.URL.Path)
		}
		if calls.Add(1) == 1 {
			<-r.Context().Done()
			return nil, r.Context().Err()
		}
		if calls.Load() == 2 {
			close(second)
		}
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(`{"roundId":"demo","turnNo":8,"nextTurnIn":1.1}`)), Request: r}, nil
	})}}
	ctx, cancel := context.WithTimeout(context.Background(), 2600*time.Millisecond)
	defer cancel()
	done := make(chan struct{})
	go func() { defer close(done); g.watch(ctx) }()
	select {
	case <-second:
	case <-ctx.Done():
		t.Fatal("stalled first turn blocked the next read")
	}
	cancel()
	<-done
	files, err := filepath.Glob(filepath.Join(dir, "*.json"))
	if err != nil || len(files) != 2 {
		t.Fatalf("captured %d requests: %v", len(files), err)
	}
	for _, name := range files {
		body, err := os.ReadFile(name)
		if err != nil || !json.Valid(body) || strings.Contains(string(body), g.token) {
			t.Fatal("invalid capture")
		}
	}
}
