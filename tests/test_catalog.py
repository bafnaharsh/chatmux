"""Dynamic options (catalog.py + the menu helpers in providers/base.py): fuzzy label matching, thinking
tiers, mode synonyms, user overrides, the seen catalog and its change log, and menu flows on a small fake
page (submenus, unavailable entries, composer toggles, menu buttons found by scanning). Also the front ends:
``--tool``, ``chatmux options --set/--cached``, MCP and HTTP. Offline: no browser, no website."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from chatmux import catalog
from chatmux.catalog import Entry
from chatmux.providers import get_provider, list_providers
from chatmux.providers import base
from chatmux.providers.base import Provider
from chatmux.types import AskOptions, ChatResult


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("CHATMUX_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


@pytest.fixture
def fast_sleep(monkeypatch):
    """Skip the pauses between menu clicks (base.py's asyncio only)."""
    real_sleep = asyncio.sleep

    class _Asyncio:
        def __getattr__(self, name):
            return getattr(asyncio, name)

        @staticmethod
        async def sleep(_delay, result=None):
            await real_sleep(0)
            return result

    monkeypatch.setattr(base, "asyncio", _Asyncio())


def E(*labels: str, **kw: Any) -> list[Entry]:
    return [Entry(label=lbl, text=lbl, **kw) for lbl in labels]


def test_catalog_provider_lifecycle_metadata():
    chatgpt = get_provider("chatgpt")
    assert chatgpt.status == "verified"
    assert chatgpt.tested
    assert chatgpt.verified_scopes
    assert get_provider("gemini").status == "verified"
    assert get_provider("perplexity").status == "verified"
    assert get_provider("claude").status == "experimental"
    assert get_provider("claude").tested is False
    assert get_provider("duckai").supports_login is False
    assert len(list_providers(include_experimental=True)) == 12
    assert len(list_providers(include_experimental=False)) == 3


# ------------------------------------------------------------------ matching


def test_norm_makes_spellings_comparable():
    assert catalog.norm("GPT-4o") == catalog.norm("gpt 4o") == catalog.norm("gpt4o") == "gpt 4 o"
    assert catalog.norm("Gemini 2.5 Pro") == "gemini 2.5 pro"
    assert catalog.norm("ｏ３-mini") == "o 3 mini"  # full-width characters (NFKC)


def test_best_match_prefers_exact_then_prefix_then_words():
    entries = E("GPT-5 Thinking", "GPT-5", "GPT-4o mini", "GPT-4o")
    assert catalog.best_match("gpt-5", entries).entry.label == "GPT-5"
    assert catalog.best_match("gpt 5 thinking", entries).how == "exact"
    m = catalog.best_match("4o", entries)
    assert m.entry.label == "GPT-4o"  # all words, fewer extra words than "GPT-4o mini"
    assert catalog.best_match("pro", E("Professional", "Gemini 3 Pro")).entry.label == "Gemini 3 Pro"


def test_best_match_close_spelling_and_priority_of_wants():
    m = catalog.best_match("gemni 3 pro", E("Gemini 3 Pro", "Gemini 3 Flash"))
    assert m.entry.label == "Gemini 3 Pro" and m.is_close
    # wants are tried in order: the first that matches anything wins
    m = catalog.best_match(["Deep research", "research"], E("Research assistant", "Deep research"))
    assert m.entry.label == "Deep research" and m.how == "exact"
    assert catalog.best_match("claude", E("GPT-5", "o3")) is None


def test_fuzzy_matches_do_not_jump_model_generations():
    assert catalog.best_match("GPT-4.5", E("GPT-5")) is None  # close spelling, other generation
    assert catalog.best_match("gpt-5.5", E("GPT-5")) is None
    m = catalog.best_match("gpt-5", E("GPT-5.5", "GPT-5.5 Thinking"))  # a point release is fine (with a warning)
    assert m.entry.label == "GPT-5.5" and m.is_close
    assert catalog.best_match("gemini 2.5", E("Gemini 2.5 Pro", "Gemini 3 Pro")).entry.label == "Gemini 2.5 Pro"


def test_substring_off_keeps_search_away_from_research():
    entries = E("Deep research", "Search")
    assert catalog.best_match("search", entries, substring=False).entry.label == "Search"
    assert catalog.best_match("search", E("Deep research"), substring=False) is None
    assert catalog.best_match("search", E("Deep research"), substring=True).how == "contains"


def test_description_match_and_unavailable_filter():
    entries = [Entry("o3", "o3 Uses advanced reasoning"), Entry("GPT-5 Pro", "GPT-5 Pro", available=False)]
    m = catalog.best_match("advanced reasoning", entries)
    assert m.entry.label == "o3" and m.how == "description"
    assert catalog.best_match("gpt-5 pro", entries, only_available=True) is None


def test_ties_are_reported_as_others():
    m = catalog.best_match("gpt", E("GPT-5", "GPT-4"))
    assert m.entry.label == "GPT-5" and m.others == ["GPT-4"]


# ------------------------------------------------------------------ thinking tiers


def test_thinking_tiers_from_label_words():
    tier = lambda s: catalog.thinking_tier(Entry(s, s))  # noqa: E731
    assert tier("Instant") == 0 and tier("Fast") == 0 and tier("Auto") == 2
    assert tier("Thinking") == 3 and tier("Deeper") == 3 and tier("Pro") == 4 and tier("Heavy") == 4
    assert tier("Thinking mini") == 2  # reducer
    assert tier("GPT-4o") is None
    # descriptions don't count
    assert catalog.thinking_tier(Entry("Opus", "Opus For complex, expert work")) is None


def test_pick_thinking_exact_nearest_and_hints():
    menu = E("Fast", "Thinking", "Pro")
    pick = lambda lvl, hints=(): catalog.pick_thinking(lvl, menu, hints)  # noqa: E731
    assert pick("off").entry.label == "Fast" and pick("off").how == "words"
    assert pick("high").entry.label == "Thinking" and pick("max").entry.label == "Pro"
    m = pick("medium")  # no tier-2 entry: nearest, toward more effort
    assert m.entry.label == "Thinking" and m.how == "tier" and m.is_close
    assert pick("low").entry.label == "Fast"
    # a renamed / new entry still maps
    assert catalog.pick_thinking("medium", E("Instant", "Auto", "Thinking")).entry.label == "Auto"
    # hints (overrides, thinking_items) come first
    assert pick("max", ["Thinking"]).entry.label == "Thinking"
    assert catalog.pick_thinking("bogus", menu) is None


def test_pick_thinking_does_not_guess_on_plain_model_lists():
    assert catalog.pick_thinking("high", E("GPT-4o mini", "Claude Haiku", "Llama 4 Scout")) is None
    # one model with "flash" in its name is not a ladder
    assert catalog.pick_thinking("max", E("Gemini 2.5 Flash", "Claude Haiku")) is None


# ------------------------------------------------------------------ overrides


class Site(Provider):
    """A provider with a model menu, a tools menu and composer toggle buttons."""

    name = "testsite"
    title = "TestSite"
    home_url = "https://test.example/"
    model_menu_openers = ("#model",)
    tools_menu_openers = ("#tools",)
    menu_item_selectors = "[role=menuitem]"
    modes = ("chat", "search", "research", "image")
    mode_items = {"image": ("Make a picture",)}
    thinking_items = {"high": ("Thinking",)}


def test_overrides_round_trip_and_validation(home):
    assert catalog.overrides("testsite") == {}
    catalog.set_override("testsite", "Mode:Research", ["Deep dive", " ", "Investigate"])
    catalog.set_override("testsite", "thinking:max", ["Heavy"])
    assert catalog.overrides("testsite") == {"mode:research": ["Deep dive", "Investigate"], "thinking:max": ["Heavy"]}
    assert json.loads((home / "options.json").read_text())["testsite"]["mode:research"] == ["Deep dive", "Investigate"]
    with pytest.raises(ValueError):
        catalog.set_override("testsite", "colour:red", ["x"])
    with pytest.raises(ValueError):
        catalog.set_override("testsite", "thinking:extreme", ["x"])
    with pytest.raises(ValueError):
        catalog.set_override("testsite", "opener:sidebar", ["#x"])
    catalog.set_override("testsite", "mode:research", None)
    assert catalog.overrides("testsite") == {"thinking:max": ["Heavy"]}


def test_wants_puts_overrides_first_then_hints_then_synonyms(home):
    site = Site()
    assert site.wants("mode", "image")[:2] == ["Make a picture", "create image"]
    assert "deep research" in site.wants("mode", "research")
    assert site.wants("model", "o3") == ["o3"]
    catalog.set_override("testsite", "mode:research", ["Investigate"])
    catalog.set_override("testsite", "model:fast", ["GPT-5 Instant"])
    assert site.wants("mode", "research")[0] == "Investigate"
    assert site.wants("model", "Fast") == ["GPT-5 Instant", "Fast"]
    assert site.wants("thinking", "high") == ["Thinking"]


# ------------------------------------------------------------------ the seen catalog


def _seen(*labels: str, group: str = "models", **kw: Any) -> dict[str, Any]:
    return {"groups": {group: [Entry(lbl, lbl).as_dict() for lbl in labels]}, **kw}


def test_observe_notes_additions_and_full_scan_removals(home):
    assert catalog.observe("testsite", "default", _seen("GPT-5", "o3"), complete=True) == {"added": [], "removed": []}
    # an ask saw part of the menu: a new entry is an addition, nothing counts as removed
    ch = catalog.observe("testsite", "default", _seen("GPT-5", "GPT-5.5"))
    assert ch == {"added": ["models: GPT-5.5"], "removed": []}
    assert catalog.known_labels("testsite", "default", "models") == ["GPT-5", "GPT-5.5", "o3"]
    # a full scan without o3: removed, and remembered with its date
    ch = catalog.observe("testsite", "default", _seen("GPT-5", "GPT-5.5", current_model="GPT-5.5"), complete=True)
    assert ch == {"added": [], "removed": ["models: o3"]}
    assert catalog.removed_since("testsite", "O3") is not None
    assert catalog.removed_since("testsite", "GPT-5") is None
    view = catalog.account_view("testsite", "default")
    assert view["current_model"] == "GPT-5.5" and view["groups"]["models"]["scanned_at"]
    assert [c["added"] or c["removed"] for c in catalog.load("testsite")["changes"]] == [["models: GPT-5.5"], ["models: o3"]]


def test_preview_maps_levels_and_modes(home):
    groups = {"models": [Entry(x, x).as_dict() for x in ("Fast", "Thinking", "Pro")],
              "tools": [Entry(x, x).as_dict() for x in ("Make a picture", "Deep research", "Web search")]}
    p = catalog.preview(Site(), groups)
    assert p["thinking_map"]["max"] == "Pro" and p["thinking_map"]["medium"] == "Thinking (closest)"
    assert p["mode_map"]["image"] == "Make a picture" and p["mode_map"]["research"] == "Deep research"
    assert p["mode_map"]["search"] == "Web search" and p["mode_map"]["video"] is None


def test_format_options_is_readable(home):
    found = {"target": "testsite:default", "current_model": "GPT-5",
             "details": {"models": [{"label": "GPT-5", "available": True}, {"label": "GPT-5 Pro", "available": False},
                                    {"label": "o3", "available": True, "via": "Legacy models"}]},
             "thinking_map": {"high": "Thinking"}, "mode_map": {"research": None},
             "changes": {"added": ["models: GPT-5"], "removed": []}, "overrides": {"mode:research": ["Investigate"]}}
    text = catalog.format_options(found)
    assert "* GPT-5" in text and "GPT-5 Pro  (unavailable" in text and "o3  [in Legacy models]" in text
    assert "+ models: GPT-5" in text and "mode:research = Investigate" in text and "not offered" in text
    assert "no menus found" in catalog.format_options({"target": "x:default"})
    empty = catalog.format_options({"target": "x:default", "cached": True, "mode_map": {"research": None}})
    assert "nothing scanned yet" in empty and "not offered" not in empty


# ------------------------------------------------------------------ menu flows on a fake page


class El:
    def __init__(self, text: str = "", *, disabled: bool = False, checked: bool = False, submenu: bool = False,
                 near: bool = True, state: str | None = None, on_click=None) -> None:
        self.text, self.disabled, self.checked, self.submenu = text, disabled, checked, submenu
        self.near, self.state, self.on_click = near, state, on_click


class Loc:
    def __init__(self, page: "Page", sel: str, els: list[El]) -> None:
        self.page, self.sel, self.els = page, sel, els

    @property
    def first(self) -> "Loc":
        return Loc(self.page, self.sel, self.els[:1])

    def nth(self, i: int) -> "Loc":
        return Loc(self.page, self.sel, self.els[i:i + 1])

    async def count(self) -> int:
        return len(self.els)

    async def is_visible(self) -> bool:
        return bool(self.els)

    async def click(self, timeout: float | None = None) -> None:
        if not self.els:
            raise TimeoutError(self.sel)
        self.page.clicks.append(self.els[0].text or self.sel)
        if self.els[0].on_click:
            self.els[0].on_click()

    async def wait_for(self, timeout: float | None = None) -> None:
        if not self.els:
            raise TimeoutError(self.sel)

    async def inner_text(self, timeout: float | None = None) -> str:
        return self.els[0].text

    async def evaluate_all(self, js: str) -> list[dict[str, Any]]:
        if js == base._COMPOSER_BUTTONS:
            return [{"label": e.text, "pressed": e.checked, "near": e.near} for e in self.els]
        return [{"text": e.text, "checked": e.checked, "disabled": e.disabled, "submenu": e.submenu} for e in self.els]

    async def evaluate(self, js: str, arg: Any = None) -> Any:
        assert js == base._TOGGLE_STATE
        return self.els[0].state


class Keyboard:
    def __init__(self, page: "Page") -> None:
        self.page = page

    async def press(self, key: str) -> None:
        if key == "Escape":
            self.page.els.pop(Site.menu_item_selectors, None)


class Page:
    """``els`` maps selectors to elements. A menu opener's click puts entries under the menu selector;
    clicking an entry (or Escape) closes the menu."""

    def __init__(self) -> None:
        self.url = "https://test.example/"
        self.els: dict[str, list[El]] = {}
        self.clicks: list[str] = []
        self.keyboard = Keyboard(self)
        self.discover: list[dict[str, Any]] = []

    def locator(self, sel: str) -> Loc:
        return Loc(self, sel, list(self.els.get(sel, [])))

    async def evaluate(self, js: str, arg: Any = None) -> Any:
        assert js == base._DISCOVER_OPENERS
        return self.discover

    def close_menu(self) -> None:
        self.els.pop(Site.menu_item_selectors, None)

    def menu(self, opener: str, entries: list[El]) -> None:
        """``opener`` opens a menu of ``entries``; clicking a plain entry closes it."""
        for e in entries:
            if not e.submenu and e.on_click is None:
                e.on_click = self.close_menu
        self.els[opener] = [El(opener, on_click=lambda: self.els.__setitem__(Site.menu_item_selectors, list(entries)))]


def _models_page(entries: list[El]) -> Page:
    page = Page()
    page.menu("#model", entries)
    return page


async def test_choose_model_fuzzy_and_records_the_pick(home, fast_sleep):
    site, page = Site(), _models_page([El("GPT-5"), El("GPT-5 Thinking"), El("GPT-4o"), El("GPT-4o mini")])
    warnings: list[str] = []
    assert await site.apply_options(page, AskOptions(model="4o"), warnings) == "GPT-4o"
    assert page.clicks[-1] == "GPT-4o" and warnings == []
    obs = site.pop_observations(page)
    assert obs["picks"] == [{"kind": "model", "requested": "4o", "picked": "GPT-4o", "match": "words"}]
    assert [i["label"] for i in obs["groups"]["models"]] == ["GPT-5", "GPT-5 Thinking", "GPT-4o", "GPT-4o mini"]
    assert site.pop_observations(page)["picks"] == []  # popped


async def test_close_spelling_warns_what_was_picked(home, fast_sleep):
    site, page = Site(), _models_page([El("Gemini 3 Pro"), El("Gemini 3 Flash")])
    warnings: list[str] = []
    assert await site.apply_options(page, AskOptions(model="gemni 3 pro"), warnings) == "Gemini 3 Pro"
    assert len(warnings) == 1 and "closest match" in warnings[0]


async def test_submenu_entries_are_found(home, fast_sleep):
    page = Page()
    legacy = [El("GPT-4o"), El("o3")]
    top = [El("GPT-5"), El("Legacy models", submenu=True)]
    top[1].on_click = lambda: page.els[Site.menu_item_selectors].extend(legacy)
    page.menu("#model", top)
    for e in legacy:
        e.on_click = page.close_menu
    site, warnings = Site(), []
    assert await site.apply_options(page, AskOptions(model="o3"), warnings) == "o3"
    assert page.clicks[-2:] == ["Legacy models", "o3"] and warnings == []
    models = site.pop_observations(page)["groups"]["models"]
    assert {"label": "o3", "available": True, "checked": False, "via": "Legacy models"} in models
    assert all(m["label"] != "Legacy models" for m in models)


async def test_unavailable_and_missing_models_warn_with_what_the_menu_offers(home, fast_sleep):
    site = Site()
    page = _models_page([El("GPT-5"), El("GPT-5 Pro", disabled=True)])
    warnings: list[str] = []
    assert await site.apply_options(page, AskOptions(model="gpt-5 pro"), warnings) is None
    assert "needs a login or a paid plan" in warnings[0] and "GPT-5 Pro" in warnings[0]
    page = _models_page([El("GPT-5"), El("o4-mini")])
    warnings = []
    assert await site.apply_options(page, AskOptions(model="claude"), warnings) is None
    assert "not found (the menu offers: GPT-5, o4-mini)" in warnings[0]
    # a label a full scan saw removed says when
    catalog.observe("testsite", "default", _seen("GPT-4.5"), complete=True)
    catalog.observe("testsite", "default", _seen("GPT-5"), complete=True)
    warnings = []
    await site.apply_options(_models_page([El("GPT-5")]), AskOptions(model="GPT-4.5"), warnings)
    assert "removed from the menu on" in warnings[0]


async def test_thinking_by_tier_and_override(home, fast_sleep):
    site = Site()
    page = _models_page([El("Instant"), El("Thinking"), El("Heavy")])
    warnings: list[str] = []
    assert await site.apply_options(page, AskOptions(thinking="max"), warnings) == "Heavy"
    assert warnings == []
    page = _models_page([El("Instant"), El("Thinking")])
    assert await site.apply_options(page, AskOptions(thinking="max"), warnings) == "Thinking"
    assert "closest" in warnings[0]
    catalog.set_override("testsite", "thinking:max", ["Instant"])
    page, warnings = _models_page([El("Instant"), El("Thinking"), El("Heavy")]), []
    assert await site.apply_options(page, AskOptions(thinking="max"), warnings) == "Instant"


async def test_mode_and_tools_from_the_tools_menu(home, fast_sleep):
    site, page = Site(), Page()
    page.menu("#tools", [El("Make a picture"), El("Deep research"), El("Study and learn"), El("Canvas", checked=True)])
    warnings: list[str] = []
    await site.apply_options(page, AskOptions(mode="research", tools=("study", "canvas")), warnings)
    assert "Deep research" in page.clicks and "Study and learn" in page.clicks
    assert "Canvas" not in page.clicks  # already on: clicking would switch it off
    assert warnings == []
    picks = site.pop_observations(page)["picks"]
    assert [(p["kind"], p["picked"]) for p in picks] == [("mode", "Deep research"), ("tool", "Study and learn"),
                                                         ("tool", "Canvas")]


class ToggleSite(Site):
    tools_menu_openers = ()  # tools are composer buttons only (DeepSeek, Qwen)


async def test_tool_as_a_composer_toggle_and_unknown_tool(home, fast_sleep):
    site, page = ToggleSite(), Page()
    page.els["button:visible, [role='button']:visible"] = [El("Think longer", state="false"), El("Search", state="false"),
                                                            El("Settings", near=False)]
    warnings: list[str] = []
    await site.apply_options(page, AskOptions(tools=("Think longer", "Translate")), warnings)
    assert page.clicks == ["Think longer"]
    assert len(warnings) == 1 and "tool 'Translate' not found" in warnings[0]
    assert "Think longer, Search" in warnings[0] and "Settings" not in warnings[0]
    obs = site.pop_observations(page)
    assert obs["picks"][0] == {"kind": "tool", "requested": "Think longer", "picked": "Think longer", "match": "exact"}
    assert [t["label"] for t in obs["groups"]["toggles"]] == ["Think longer", "Search"]


async def test_menu_button_found_by_scanning_is_learned(home, fast_sleep, monkeypatch):
    site, page = Site(), Page()
    entries = [El("GPT-5"), El("o3")]
    page.menu("#new-switcher", entries)  # the adapter's "#model" is gone
    page.discover = [{"sel": "#nothing", "score": 3}, {"sel": "#new-switcher", "score": 2}]
    real_open = Site._open_menu

    async def quick_open(self, page, openers, timeout=8.0, group=None):  # no 8 s wait for the old button
        return await real_open(self, page, openers, 0.0, group)

    monkeypatch.setattr(Site, "_open_menu", quick_open)
    warnings: list[str] = []
    assert await site.apply_options(page, AskOptions(model="o3"), warnings) == "o3"
    assert catalog.learned_openers("testsite", "models") == ["#new-switcher"]
    assert site._openers("models", site.model_menu_openers)[0] == "#new-switcher"  # tried first next time
    page.discover = []
    assert await site.apply_options(page, AskOptions(model="gpt-5"), warnings) == "GPT-5"


async def test_a_menu_that_did_not_open_is_not_waited_for_again(home, fast_sleep, monkeypatch):
    site, page, scans = Site(), Page(), []

    async def discover(self, page, group):
        scans.append(group)
        return False

    real_open = Site._open_menu

    async def quick_open(self, page, openers, timeout=8.0, group=None):
        return await real_open(self, page, openers, 0.0, group)

    monkeypatch.setattr(Site, "_discover_menu", discover)
    monkeypatch.setattr(Site, "_open_menu", quick_open)
    warnings: list[str] = []
    await site.apply_options(page, AskOptions(mode="research", tools=("a", "b")), warnings)
    assert scans == ["tools"] and len(warnings) == 3  # one wait for the missing tools menu, not three
    assert "its menu did not open" in warnings[0]
    site.pop_observations(page)  # the next ask tries again
    await site.apply_options(page, AskOptions(mode="research"), [])
    assert scans == ["tools", "tools"]


async def test_list_options_scans_menus_and_toggles(home, fast_sleep):
    site, page = Site(), Page()
    page.menu("#model", [El("GPT-5"), El("GPT-5 Pro", disabled=True)])
    page.els["#model"][0].text = "GPT-5\nv2"  # the button shows the current model
    page.menu("#tools", [El("Deep research"), El("Canvas")])
    page.els["button:visible, [role='button']:visible"] = [El("DeepThink")]
    found = await site.list_options(page)
    assert found["current_model"] == "GPT-5"
    assert [i["label"] for i in found["groups"]["models"]] == ["GPT-5", "GPT-5 Pro"]
    assert found["groups"]["models"][1]["available"] is False
    assert [i["label"] for i in found["groups"]["tools"]] == ["Deep research", "Canvas"]
    assert found["groups"]["toggles"][0]["label"] == "DeepThink"


def test_ask_options_tools_normalised():
    assert AskOptions(tools="Canvas").tools == ("Canvas",)
    assert AskOptions(tools=["  Canvas ", "", "Study"]).tools == ("Canvas", "Study")
    assert AskOptions().is_default()
    assert not AskOptions(tools=("Canvas",)).is_default()


# ------------------------------------------------------------------ client and front ends


def test_client_files_observations_and_lists_cached(home):
    from chatmux.client import ChatMux

    class Prov:
        name = "chatgpt"

        def pop_observations(self, page):
            return {"groups": {"models": [Entry("GPT-5", "GPT-5").as_dict()]}, "current_model": "GPT-5",
                    "picks": [{"kind": "model", "requested": "5", "picked": "GPT-5", "match": "words"}]}

    from chatmux import config

    config.set_account_state("chatgpt", "work", "login")  # accounts set up (accounts_for gives a dict)
    config.set_account_state("chatgpt", "default", "anonymous")
    assert asyncio.run(ChatMux().list_options("chatgpt", cached=True))["models"] == []  # nothing scanned yet
    picks = ChatMux._file_observations(Prov(), "default", object())
    assert picks[0]["picked"] == "GPT-5"
    found = asyncio.run(ChatMux().list_options("chatgpt", cached=True))
    assert found["target"] == "chatgpt:default" and found["cached"] is True
    assert found["models"] == ["GPT-5"] and found["current_model"] == "GPT-5" and found["scanned_at"]
    assert found["thinking_map"]["max"] is None  # one plain model is not a thinking ladder
    ChatMux._file_observations(Prov(), "work", object())
    assert asyncio.run(ChatMux().list_options("chatgpt:work", cached=True))["target"] == "chatgpt:work"
    catalog.observe("gemini", "second", _seen("Fast"), complete=True)  # only a non-default account scanned
    assert asyncio.run(ChatMux().list_options("gemini", cached=True))["target"] == "gemini:second"

    class Broken:
        name = "chatgpt"

        def pop_observations(self, page):
            raise RuntimeError("page closed")

    assert ChatMux._file_observations(Broken(), "default", object()) == []


def _run_cli(argv: list[str]) -> int:
    from chatmux import cli

    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    return e.value.code


def test_cli_options_set_unset_cached(home, capsys):
    assert _run_cli(["options", "chatgpt", "--set", "mode:research=Deep research|Run deep research",
                     "--set", "tool:study=Study and learn"]) == 0
    out = capsys.readouterr().out
    assert "mode:research = Deep research | Run deep research" in out
    assert catalog.overrides("chatgpt")["tool:study"] == ["Study and learn"]
    assert _run_cli(["options", "chatgpt", "--unset", "tool:study", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["overrides"] == {"mode:research": ["Deep research", "Run deep research"]}
    assert _run_cli(["options", "chatgpt", "--set", "nonsense"]) == 2
    assert _run_cli(["options", "chatgpt", "--set", "colour:red=x"]) == 2
    catalog.observe("chatgpt", "default", _seen("GPT-5", "o3"), complete=True)
    capsys.readouterr()
    assert _run_cli(["options", "chatgpt", "--cached"]) == 0
    out = capsys.readouterr().out
    assert "chatgpt:default" in out and "GPT-5" in out and "mode:research = Deep research" in out


def test_cli_tool_flag_reaches_stream_kwargs():
    from chatmux import cli

    parser = cli.build_parser()
    args = parser.parse_args(["ask", "chatgpt", "q", "--tool", "Canvas", "--tool", "Study and learn"])
    assert cli._ask_kwargs(args)["tools"] == ["Canvas", "Study and learn"]
    args = parser.parse_args(["ask", "chatgpt", "q"])
    assert "tools" not in cli._ask_kwargs(args)


def test_mcp_override_tool_and_result_options(home):
    from chatmux import mcp_server

    out = asyncio.run(mcp_server.set_option_override("chatgpt", "mode:research", ["Deep research"]))
    assert out == {"provider": "chatgpt", "overrides": {"mode:research": ["Deep research"]}}
    assert "error" in asyncio.run(mcp_server.set_option_override("chatgpt", "bad", ["x"]))
    assert "error" in asyncio.run(mcp_server.set_option_override("nosuchsite", "mode:research", ["x"]))
    assert asyncio.run(mcp_server.set_option_override("chatgpt", "mode:research"))["overrides"] == {}
    r = ChatResult(provider="chatgpt", account="default", text="hi",
                   meta={"options": [{"kind": "tool", "requested": "canvas", "picked": "Canvas"}], "x": 1})
    d = mcp_server._result(r, include_reasoning=False)
    assert d["options"][0]["picked"] == "Canvas" and "meta" not in d
    assert "set_option_override" in mcp_server.INSTRUCTIONS


def test_http_options_endpoints(home):
    from fastapi.testclient import TestClient

    from chatmux import server

    catalog.observe("chatgpt", "default", _seen("GPT-5"), complete=True)
    with TestClient(server.create_app()) as client:
        r = client.put("/v1/options/chatgpt/overrides", json={"key": "mode:research", "labels": ["Deep research"]})
        assert r.status_code == 200 and r.json()["overrides"] == {"mode:research": ["Deep research"]}
        assert client.put("/v1/options/chatgpt/overrides", json={"key": "bad", "labels": ["x"]}).status_code == 400
        assert client.put("/v1/options/chatgpt/overrides", json={"key": "mode:x", "labels": 3}).status_code == 400
        r = client.get("/v1/options/chatgpt", params={"cached": "true"})
        assert r.status_code == 200 and r.json()["models"] == ["GPT-5"]
        assert r.json()["overrides"] == {"mode:research": ["Deep research"]}
        bad = client.post("/v1/chat/completions", json={"model": "chatgpt", "tools": [1],
                                                        "messages": [{"role": "user", "content": "hi"}]})
        assert bad.status_code == 400 and "tools must be" in bad.json()["error"]["message"]
    r = ChatResult(provider="chatgpt", account="default", text="hi", meta={"options": [{"picked": "Canvas"}]})
    assert server._ext(r)["options"] == [{"picked": "Canvas"}]
