"""Structured hub errors: every one carries a code and, where possible, what to do next."""

from __future__ import annotations

from typing import Any


class HubError(Exception):
    code = "hub_error"

    def __init__(self, message: str, *, hint: str | None = None, **details: Any) -> None:
        super().__init__(message)
        self.message, self.hint, self.details = message, hint, details

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.hint:
            out["hint"] = self.hint
        if self.details:
            out["details"] = self.details
        return out


class InvalidRequest(HubError):
    code = "invalid_request"


class NotFound(HubError):
    code = "not_found"


class NotRunnable(HubError):
    """The model exists in the catalog but cannot run here; ``details['missing']`` says why."""

    code = "not_runnable"


class SecurityError(HubError):
    code = "security"


class ConfirmationRequired(HubError):
    """A hosted adapter would send the prompt or files off this machine."""

    code = "confirmation_required"
