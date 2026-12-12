package main

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"log"
	"net/http"
	"net/http/httptrace"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
)

type gameClient struct {
	http       *http.Client
	token      string
	archiveDir string
	gate       readGate
}

// Timestamps relative to the request start. Connection time includes waiting
// for the pool, the environment proxy and TLS on a fresh connection.
type networkTiming struct {
	Protocol    string `json:"protocol,omitempty"`
	Reused      bool   `json:"reused"`
	ConnectedUS int64  `json:"connectedUs,omitempty"`
	WrittenUS   int64  `json:"writtenUs,omitempty"`
	FirstByteUS int64  `json:"firstByteUs,omitempty"`
	ReadUS      int64  `json:"readUs,omitempty"`
}

type arenaTurn struct {
	RoundID    string  `json:"roundId,omitempty"`
	TurnNo     *int    `json:"turnNo,omitempty"`
	NextTurnIn float64 `json:"nextTurnIn"`
}

type capture struct {
	Schema      int           `json:"schemaVersion"`
	StartedAt   time.Time     `json:"startedAt"`
	CompletedAt time.Time     `json:"completedAt"`
	DurationMS  int64         `json:"durationMs"`
	Timing      networkTiming `json:"network"`
	RetryMS     int64         `json:"retryAfterMs,omitempty"`
	Server      string        `json:"server"`
	Path        string        `json:"path"`
	Source      string        `json:"source"`
	Status      int           `json:"httpStatus,omitempty"`
	Error       string        `json:"error,omitempty"`
	Timeout     bool          `json:"timeout,omitempty"`
	*arenaTurn
	Response    json.RawMessage `json:"response,omitempty"`
	RawResponse []byte          `json:"rawResponseBase64,omitempty"`
	body        []byte
	retryAfter  time.Duration
}

func (g *gameClient) capture(ctx context.Context, path, source string) (result capture) {
	if !g.gate.wait(ctx) {
		return capture{Path: path, Error: "game API wait cancelled", Timeout: errors.Is(ctx.Err(), context.DeadlineExceeded)}
	}
	started := time.Now()
	var connected, written, firstByte atomic.Int64
	var reused atomic.Bool
	trace := &httptrace.ClientTrace{
		GotConn: func(info httptrace.GotConnInfo) {
			reused.Store(info.Reused)
			connected.Store(time.Since(started).Microseconds())
		},
		WroteRequest: func(info httptrace.WroteRequestInfo) {
			if info.Err == nil {
				written.Store(time.Since(started).Microseconds())
			}
		},
		GotFirstResponseByte: func() { firstByte.Store(time.Since(started).Microseconds()) },
	}
	ctx = httptrace.WithClientTrace(ctx, trace)
	result = capture{Schema: 1, StartedAt: started.UTC(), Server: gameAPI, Path: path, Source: source}
	defer func() {
		result.CompletedAt = time.Now().UTC()
		result.DurationMS = time.Since(started).Milliseconds()
		result.Timing.ConnectedUS = connected.Load()
		result.Timing.WrittenUS = written.Load()
		result.Timing.FirstByteUS = firstByte.Load()
		result.Timing.Reused = reused.Load()
		if err := g.save(result); err != nil {
			log.Printf("game archive write failed for %s: %v", path, err)
			result.Error = "could not archive game API response"
		}
	}()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, gameAPI+path, nil)
	if err != nil {
		result.Error = "could not build game API request"
		return
	}
	req.Header.Set("X-Auth-Token", g.token)
	resp, err := g.http.Do(req)
	if err != nil {
		result.Error = "game API unavailable"
		result.Timeout = errors.Is(err, context.DeadlineExceeded)
		return
	}
	defer resp.Body.Close()

	result.Status = resp.StatusCode
	result.Timing.Protocol = resp.Proto
	if retry := resp.Header.Get("Retry-After"); retry != "" {
		if seconds, err := strconv.Atoi(retry); err == nil && seconds >= 0 && seconds <= 86400 {
			result.retryAfter = time.Duration(seconds) * time.Second
		} else if until, err := http.ParseTime(retry); err == nil {
			result.retryAfter = time.Until(until)
		}
	}
	if result.Status == http.StatusTooManyRequests || result.retryAfter > 0 {
		result.retryAfter = max(result.retryAfter, time.Second)
		result.RetryMS = result.retryAfter.Milliseconds()
		g.gate.pause(time.Now().Add(result.retryAfter))
	}
	result.body, err = io.ReadAll(resp.Body)
	result.Timing.ReadUS = time.Since(started).Microseconds()
	if err != nil {
		result.Error = "could not read complete game API response"
		result.Timeout = errors.Is(err, context.DeadlineExceeded)
		result.RawResponse = result.body
		return
	}
	if !json.Valid(result.body) {
		result.RawResponse = result.body
		result.Error = "game API returned invalid JSON"
		return
	}
	result.Response = result.body
	if path == "/api/arena" && result.Status == http.StatusOK {
		var turn arenaTurn
		if json.Unmarshal(result.body, &turn) == nil && turn.RoundID != "" && turn.TurnNo != nil {
			result.arenaTurn = &turn
		}
	}
	return
}

func (g *gameClient) save(result capture) error {
	file, err := os.CreateTemp(g.archiveDir, ".capture-*.tmp")
	if err != nil {
		return err
	}
	defer os.Remove(file.Name())
	writeErr := json.NewEncoder(file).Encode(result)
	if writeErr == nil {
		writeErr = file.Sync()
	}
	if err := errors.Join(writeErr, file.Close()); err != nil {
		return err
	}
	id := strings.TrimSuffix(strings.TrimPrefix(filepath.Base(file.Name()), ".capture-"), ".tmp")
	name := result.StartedAt.Format("20060102T150405.000000000Z") + "-" + id + ".json"
	return os.Rename(file.Name(), filepath.Join(g.archiveDir, name))
}
