"""Urban-context specific errors (must abort the job, not skip users)."""


class UrbanContextError(RuntimeError):
    """Raised for urban-context resource/rerank failures that must abort the run."""
