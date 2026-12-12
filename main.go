package main

import (
	"context"
	"errors"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"
)

const gameAPI = "https://games-test.datsteam.dev"

func readHandler(game *gameClient) http.Handler {
	mux := http.NewServeMux()
	for _, path := range []string{"/api/arena", "/api/logs"} {
		mux.HandleFunc("GET "+path, func(w http.ResponseWriter, r *http.Request) {
			ctx, cancel := context.WithTimeout(r.Context(), 8*time.Second)
			defer cancel()
			result := game.capture(ctx, r.URL.Path, "http")
			if result.Error != "" {
				status := http.StatusBadGateway
				if result.Timeout {
					status = http.StatusGatewayTimeout
				}
				http.Error(w, result.Error, status)
				return
			}
			w.Header().Set("Cache-Control", "no-store")
			w.Header().Set("X-Content-Type-Options", "nosniff")
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(result.Status)
			_, _ = w.Write(result.body)
		})
	}
	return mux
}

func main() {
	token := strings.TrimSpace(os.Getenv("DATS_TOKEN"))
	if token == "" {
		log.Fatal("DATS_TOKEN is required")
	}
	port := os.Getenv("PORT")
	if port == "" {
		port = "3000"
	}
	client := &http.Client{
		Timeout: 8 * time.Second,
		CheckRedirect: func(_ *http.Request, _ []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
	archiveDir := os.Getenv("DATS_ARCHIVE_DIR")
	if archiveDir == "" {
		archiveDir = "game-data"
	}
	if err := os.MkdirAll(archiveDir, 0700); err != nil {
		log.Fatal(err)
	}
	game := &gameClient{http: client, token: token, archiveDir: archiveDir}
	server := &http.Server{
		Addr:              "127.0.0.1:" + port,
		Handler:           readHandler(game),
		ReadHeaderTimeout: 3 * time.Second,
		WriteTimeout:      12 * time.Second,
		IdleTimeout:       30 * time.Second,
	}

	// A second instance on a busy port must exit before spending any token quota.
	listener, err := net.Listen("tcp", server.Addr)
	if err != nil {
		log.Fatal(err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	watcherDone := make(chan struct{})
	go func() {
		defer close(watcherDone)
		game.watch(ctx)
	}()
	serveDone := make(chan error, 1)
	go func() { serveDone <- server.Serve(listener) }()
	log.Printf("DatsEscape read service listening on %s", server.Addr)
	select {
	case err := <-serveDone:
		stop()
		<-watcherDone
		if !errors.Is(err, http.ErrServerClosed) {
			log.Fatal(err)
		}
	case <-ctx.Done():
		shutdown, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		if err := server.Shutdown(shutdown); err != nil {
			log.Fatal(err)
		}
		<-watcherDone
	}
}
