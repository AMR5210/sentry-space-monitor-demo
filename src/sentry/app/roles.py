"""Roles of the person using the app: owner and staff. The permission table lives in code and is enforced in Runtime (not only hidden in the UI).

Staff can ask, propose a correction (it stays pending), view corrections and simulate an event; staff cannot confirm, delete or reject a pending correction: those are the owner's.
There is no authentication in this demo: the role is chosen in the UI, so the table is a permission model, not a security boundary against a determined user (stated in the report).
"""
from __future__ import annotations

from enum import Enum


class Role(str, Enum):
    OWNER = "owner"
    STAFF = "staff"


class PermissionDenied(PermissionError):
    """The role may not do this action."""


PERMISSIONS: dict[str, frozenset[Role]] = {
    "ask": frozenset(Role),
    "view_corrections": frozenset(Role),
    "propose": frozenset(Role),
    "simulate_event": frozenset(Role),
    "confirm": frozenset({Role.OWNER}),
    "delete": frozenset({Role.OWNER}),
    "reject": frozenset({Role.OWNER}),
}  # the actions are what a person does, not the names of tools: the tool registry stays in tools.py


def as_role(value: "Role | str") -> Role:
    return value if isinstance(value, Role) else Role(str(value).lower())


def can(role: "Role | str", action: str) -> bool:
    return as_role(role) in PERMISSIONS.get(action, frozenset())


def require(role: "Role | str", action: str) -> Role:
    r = as_role(role)
    if not can(r, action):
        raise PermissionDenied(f"the {r.value} role may not {action.replace('_', ' ')}")
    return r
