package main

import (
	"bufio"
	"context"
	"encoding/json"
	"os"
	"time"

	"datsescape/strategy"
)

func main() {
	planner := strategy.NewPlanner()
	planner.ObserveOnly = true
	input := bufio.NewScanner(os.Stdin)
	input.Buffer(make([]byte, 65536), 8<<20)
	output := json.NewEncoder(os.Stdout)
	for input.Scan() {
		var inputFrame struct {
			strategy.Arena
			PreviousAccepted bool `json:"_gtAccepted"`
		}
		if err := json.Unmarshal(input.Bytes(), &inputFrame); err != nil {
			if output.Encode(map[string]string{"error": err.Error()}) != nil {
				return
			}
			continue
		}
		planner.ObserveOnly = !inputFrame.PreviousAccepted
		ctx, cancel := context.WithTimeout(context.Background(), 35*time.Millisecond)
		command := planner.Plan(ctx, inputFrame.Arena)
		cancel()
		if output.Encode(command) != nil {
			return
		}
	}
}
