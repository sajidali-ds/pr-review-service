class ToolError(Exception):
    """A tool could not do what was asked. The message is written for the MODEL: it is sent
    back as the tool's result so the model can correct itself (fix a path, narrow a search).
    Never put secrets or internal details in it."""
