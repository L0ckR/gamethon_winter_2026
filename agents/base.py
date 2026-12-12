"""Base agent interface shared identically between sim/ and live API."""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Dict

from agents.memory import WorldMemory


class BaseAgent(ABC):
    name: str = "base"

    def __init__(self, params: Dict[str, Any] | None = None) -> None:
        self.params: Dict[str, Any] = dict(params or {})
        self.mem = WorldMemory()
        self.last_debug: Dict[str, Any] = {}

    def reset(self) -> None:
        self.mem = WorldMemory()
        self.last_debug = {}

    @abstractmethod
    def act(self, obs: dict) -> dict:
        """Accepts GET /api/arena JSON dict, returns POST /api/move JSON dict."""
        raise NotImplementedError
