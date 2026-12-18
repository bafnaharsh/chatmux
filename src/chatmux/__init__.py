"""chatmux: use web LLM chat apps from scripts and agents via your own browser session.

The public library API: ``ChatMux`` (async client, see client.py), ``ask_sync`` and the result/error types.
UsageLimit (a ResponseError subclass), AttachmentError and JobNotFound are not re-exported here; import them
from ``chatmux.errors``.
"""

from .client import ChatMux, ask_sync
from .errors import (
    AllAttemptsFailed,
    AnonymousNotSupported,
    BrowserError,
    NotLoggedIn,
    ProviderNotSetUp,
    ResponseError,
    SendFailed,
    UnknownProvider,
    ChatMuxError,
)
from .types import ChatResult, StreamEvent

__version__ = "0.1.0"

__all__ = [
    "ChatMux", "ask_sync", "ChatResult", "StreamEvent",
    "ChatMuxError", "AllAttemptsFailed", "ProviderNotSetUp", "NotLoggedIn", "AnonymousNotSupported",
    "BrowserError", "SendFailed", "ResponseError", "UnknownProvider",
]
