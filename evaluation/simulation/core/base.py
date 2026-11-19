"""Structural interfaces for simulator environments and policy transports."""

from typing import Any, Protocol


class PolicyClient(Protocol):
    metadata: dict[str, Any]

    def predict_action(self, request: dict[str, Any]) -> dict[str, Any]: ...
    def close(self) -> None: ...


class BaseSimEnv(Protocol):
    def step(self, action: Any) -> Any: ...
