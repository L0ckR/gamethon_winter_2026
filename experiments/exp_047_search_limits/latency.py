"""Measure all budgets on identical server turns."""

from experiments.exp_046_root_budget.latency import measure

from .evaluate import CONFIGS, OUT, config

if __name__ == "__main__":
    measure(CONFIGS, config, OUT)
