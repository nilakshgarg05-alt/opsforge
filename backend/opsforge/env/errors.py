"""Structured errors a tool can return to the agent."""


class ToolError(Exception):
    """
    A tool refused the action (unknown ID, refund too large, ...).

    The environment turns this into an observation like
        {"error": {"code": "not_found", "message": "No customer with id cus_9999"}}
    so the agent can read it and try again. It never crashes the episode.
    `code` is a short fixed string, so failures can be counted and grouped later.
    """

    def __init__(self, code: str, message: str, details: dict | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_observation(self) -> dict:
        error = {"code": self.code, "message": self.message}
        if self.details:
            error["details"] = self.details
        return {"error": error}
