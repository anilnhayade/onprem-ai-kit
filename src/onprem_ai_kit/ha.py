"""High-availability layout helpers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HaLayout:
    enabled: bool
    scheme: str
    active_servers: int
    spare_servers: int
    total_servers: int
    notes: str


def ha_layout(active_servers: int, enabled: bool = True) -> HaLayout:
    """N+1 servers: one spare that can take the load of a failed node."""
    if active_servers < 1:
        raise ValueError("active_servers must be >= 1")
    if not enabled:
        return HaLayout(
            enabled=False,
            scheme="none",
            active_servers=active_servers,
            spare_servers=0,
            total_servers=active_servers,
            notes="HA disabled. A single node failure takes capacity offline.",
        )
    spare = 1
    return HaLayout(
        enabled=True,
        scheme="n+1",
        active_servers=active_servers,
        spare_servers=spare,
        total_servers=active_servers + spare,
        notes=(
            "N+1: keep one spare server with the same GPU count. "
            "Put the spare on a separate PDU and, if possible, a separate rack."
        ),
    )
