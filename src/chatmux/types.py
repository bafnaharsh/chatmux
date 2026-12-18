"""Public data types shared by the engine (client.py), the provider adapters and every front end.

``AskOptions`` goes in (web-app features to switch on), ``StreamEvent`` comes out while an answer streams, and
``ChatResult`` is the finished answer. ``ChatResult.to_dict()`` is the JSON shape the CLI (``--json``), the
MCP server, the HTTP server and background jobs return, so its fields are part of the public contract.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

EventType = Literal["text", "reasoning", "status", "conversation", "done"]

# Modes a provider may support (each adapter declares which ones it implements).
MODES = ("chat", "search", "research", "image", "video", "canvas")


@dataclass
class AskOptions:
    """Web-app features to switch on before sending.

    model     provider-specific model / mode name, matched against the site's picker
              (e.g. "gpt-5", "opus", "deeper", "carbon"). ``chatmux options <provider>`` lists them.
    thinking  None (site default) | "off" | "low" | "medium" | "high" | "max"
    mode      None/"chat" | "search" | "research" (deep research) | "image" | "video" | "canvas"
    temporary don't save in history where supported
    save_media download generated images/videos to ~/.chatmux/media
    tools     extra tools to switch on, by their label in the site's UI (tools menu entries or composer
              toggle buttons, e.g. ("Canvas",) or ("Study and learn",)): works for tools added after this
              package was written. ``chatmux options <provider>`` lists what the page offers.

    ``model``, ``thinking``, ``mode`` and ``tools`` are matched against what the page shows at the time
    (fuzzy, see catalog.py), so renamed or newly added entries keep working; overrides in
    ~/.chatmux/options.json win over the built-in hints.
    """

    model: str | None = None
    thinking: str | None = None
    mode: str | None = None
    temporary: bool = False
    save_media: bool = True
    tools: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.tools, str):
            self.tools = (self.tools,)
        self.tools = tuple(t.strip() for t in (self.tools or ()) if t and t.strip())

    def is_default(self) -> bool:
        """Nothing to switch on: the engine then skips ``apply_options`` (no picker/menu clicks at all).

        ``save_media`` is not considered: it only affects what happens after the answer.
        """
        return not (self.model or self.thinking or (self.mode and self.mode != "chat") or self.temporary
                    or self.tools)


@dataclass
class StreamEvent:
    """One incremental piece of an answer.

    type == "text":      ``delta`` is new answer text
    type == "reasoning": ``delta`` is new thinking/reasoning text (if the provider exposes it)
    type == "status":    ``delta`` is a progress note (e.g. "deep research started")
    type == "conversation": ``delta`` is the conversation id, as soon as it is known
    type == "done":      ``result`` holds the complete ChatResult

    Text deltas are diffs of the parser's cumulative snapshots. If the site re-renders earlier text, printed
    deltas cannot be retracted, so the concatenated deltas may differ slightly from ``ChatResult.text``,
    which is authoritative.
    """

    type: EventType
    delta: str = ""
    result: "ChatResult | None" = None


@dataclass
class Media:
    """A generated image/video (or file) found in the answer stream or on the page."""

    kind: Literal["image", "video", "file"]
    url: str
    path: str | None = None  # local copy, when downloaded


@dataclass
class ChatResult:
    """The complete answer of one ask.

    text        the full answer (authoritative, see StreamEvent)
    source      "network" = decoded from the site's stream; "dom" = read from the page because the stream
                format was not recognised (adapter drift: a warning and usually a diagnostics bundle go with it)
    warnings    must always be read by callers: they report options/modes that were not applied, files that
                were bundled, failover to another account/target, DOM fallback, missing media, ...
    meta        parser extras (e.g. response ids, message_limit); "diagnostics": the path of a bundle saved
                for this ask (adapter drift, or the diagnostics setting is "always"); "handoff": set when
                the conversation moved here from another provider/account (history.Plan.meta)
    sources     cited web sources, each {"title", "url"}, de-duplicated by url
    model       the model the picker selected or the stream reported; None when neither is known (a
                requested model that was not applied is reported in warnings, not here)
    """

    provider: str
    text: str
    account: str = "default"
    reasoning: str = ""
    conversation_id: str | None = None
    url: str | None = None
    model: str | None = None
    media: list[Media] = field(default_factory=list)
    sources: list[dict[str, str]] = field(default_factory=list)
    source: Literal["network", "dom"] = "network"
    warnings: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def target(self) -> str:
        """The "provider:account" that answered (may differ from the requested target after failover)."""
        return f"{self.provider}:{self.account}"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["target"] = self.target
        return d
