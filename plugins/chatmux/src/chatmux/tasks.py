"""Multi-model tools.

council
    Several models answer the same question independently. Optionally they then read each
    other's answers under shuffled labels ("Panelist A", ...) and revise theirs for a few rounds.
    Finally a judge model writes one synthesis. Prompts never include the targets; when the judge
    is one of the panelists, its own answer is left out of the prompt it judges (unless it is the
    only answer) to reduce self-preference. A model can still recognise its own answer or writing
    style, so the labels are not a guarantee of anonymity.

review / decide / plan / diagnose
    Prompt templates for common agent tasks. They run on one model, or as a council when
    several targets are given. review, decide and diagnose end with a machine-readable line
    (VERDICT: / CHOICE: / ROOT CAUSE:) that is parsed into ``verdict``, and the panel's
    individual verdicts are tallied in ``votes``.

Every panel/debate/judge call is a separate ``llm.ask`` (a new chat, unless ``ask_kwargs`` say
otherwise): each prompt carries all the context it needs (question, own previous answer, the
others' answers), so no site-side memory is involved. Shuffled labels and omitted targets reduce
brand bias, and a judge that is also a panelist is not shown its own answer when another remains;
a model may still recognise its own answer. Results are CouncilResult even for a single-model
task, so callers (CLI, MCP, HTTP, background jobs) handle one shape.

    async with ChatMux() as llm:
        r = await council(llm, "Is this migration safe?", ["chatgpt", "gemini", "perplexity"], judge="chatgpt")
        print(r.text)
        r = await run_task(llm, "review", "focus on error handling", ["chatgpt", "gemini"], files=["src/"])
        print(r.verdict, r.votes)
"""

from __future__ import annotations

import asyncio
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Sequence

from .errors import ChatMuxError

if TYPE_CHECKING:
    from .client import ChatMux

Notify = Callable[[str], None]  # progress callback (jobs write it into the job's progress note)
LABELS = "ABCDEFGHIJKLMNOP"  # one per panelist, so at most 16 panelists


@dataclass
class Task:
    """A prompt template.

    instructions        the panelist prompt; goes through str.format with ``focus`` only, so it must
                        not contain other braces. When ``verdict_re`` is set its LAST line must be
                        the "End with exactly one line: ..." rule: council re-sends that line in
                        debate rounds so revised answers keep the verdict line.
    judge_instructions  replaces the judge's default job in judge_prompt
    verdict_re          finds the verdict (group 1); applied with re.I | re.M, last match wins
    """

    name: str
    summary: str
    instructions: str
    judge_instructions: str
    verdict_re: str | None = None


_REVIEW_VERDICT = "End with exactly one line: VERDICT: APPROVE, VERDICT: REQUEST_CHANGES or VERDICT: NEEDS_DISCUSSION."

TASKS: dict[str, Task] = {
    "review": Task(
        "review",
        "Review code, a design or a document; ends with VERDICT: APPROVE / REQUEST_CHANGES / NEEDS_DISCUSSION.",
        "You are a meticulous senior reviewer. Review the material provided{focus}.\n"
        "Report concrete problems only: bugs, wrong behaviour, security issues, missing edge cases, "
        "risky or unclear design. For each one give where it is, what goes wrong (a concrete scenario), "
        "and a fix. Order them by severity. No praise, and no style nits unless they cause real problems.\n"
        + _REVIEW_VERDICT,
        "Merge the panel's reviews into one deduplicated list of findings, ordered by severity. Keep a "
        "finding only if the material supports it; drop ones you can show are wrong, and say why in one "
        "line. Note how many panelists raised each finding.\n" + _REVIEW_VERDICT,
        r"VERDICT:\W*(APPROVE|REQUEST_CHANGES|NEEDS_DISCUSSION)",
    ),
    "decide": Task(
        "decide",
        "Pick between options; ends with CHOICE: <option>.",
        "Decide the question below{focus}. Weigh each option against the stated goals and constraints: "
        "costs, risks, reversibility, and what would have to be true for each to be the right call. "
        "Be decisive.\nEnd with exactly one line: CHOICE: <the chosen option, written exactly as listed>.",
        "Weigh the panel's arguments, settle the disagreements, and make the final call. Explain the "
        "deciding factors briefly.\nEnd with exactly one line: CHOICE: <the chosen option, written exactly as listed>.",
        r"CHOICE:\s*\**\s*(.+?)\s*\**\s*$",
    ),
    "plan": Task(
        "plan",
        "Write a concrete, ordered implementation plan with risks and open questions.",
        "Write a concrete plan to achieve the goal below{focus}. Give ordered steps, each with what to "
        "do, where, and how to verify it is done. Then list the main risks with mitigations, and the "
        "open questions that block or change the plan.",
        "Merge the panel's plans into one plan: keep the best ordering, fill gaps any panelist spotted, "
        "drop steps that are unnecessary, and list risks and open questions once.",
        None,
    ),
    "diagnose": Task(
        "diagnose",
        "Find the root cause of a bug or failure; ends with ROOT CAUSE: <one sentence>.",
        "Diagnose the problem below{focus}. Rank the likely root causes. For each give the evidence for "
        "and against it, and the quickest check that would confirm or rule it out. Then give the fix "
        "for the most likely cause.\nEnd with exactly one line: ROOT CAUSE: <the most likely cause, one sentence>.",
        "Weigh the panel's diagnoses against the evidence. Rank the causes, say which checks would settle "
        "it, and give the fix for the most likely one.\n"
        "End with exactly one line: ROOT CAUSE: <the most likely cause, one sentence>.",
        r"ROOT CAUSE:\s*\**\s*(.+?)\s*$",
    ),
}


@dataclass
class PanelAnswer:
    """One panelist's answer in one round. ``target`` is the "provider:account" that answered (the
    requested target when it failed); ``error`` set means ``text`` is empty and it is left out."""

    label: str
    target: str
    text: str = ""
    error: str | None = None
    conversation_id: str | None = None
    verdict: str | None = None


@dataclass
class CouncilResult:
    question: str
    answers: list[PanelAnswer]  # final answers (after any debate rounds)
    rounds: list[list[PanelAnswer]] = field(default_factory=list)  # every round; the first is independent
    synthesis: str | None = None
    judge: str | None = None
    judge_conversation_id: str | None = None
    task: str | None = None
    verdict: str | None = None
    votes: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        """The synthesis, or the single answer when no judge ran."""
        if self.synthesis:
            return self.synthesis
        ok = [a for a in self.answers if not a.error]
        return ok[0].text if ok else ""

    # to_dict / from_dict: background jobs store a council's result as JSON (jobs._run), and the CLI
    # rebuilds it to print a finished job.
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["text"] = self.text  # a property: added for readers of the JSON, dropped again by from_dict
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CouncilResult":
        fields = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        fields["answers"] = [PanelAnswer(**a) for a in d.get("answers") or []]
        fields["rounds"] = [[PanelAnswer(**a) for a in rnd] for rnd in d.get("rounds") or []]
        return cls(**fields)


def parse_verdict(task: str | None, text: str) -> str | None:
    """The machine-readable last line of a task answer (the last match wins).

    The last match, because an answer may quote the instruction line or mention a verdict earlier.
    review verdicts are upper-cased; CHOICE / ROOT CAUSE are free text and kept as written, so
    ``votes`` only groups answers that match exactly.
    """
    t = TASKS.get(task or "")
    if not t or not t.verdict_re or not text:
        return None
    found = re.findall(t.verdict_re, text, re.I | re.M)
    if not found:
        return None
    v = found[-1].strip().strip("*`").strip()
    return v.upper() if task == "review" else v


def _answers_block(answers: Sequence[PanelAnswer], exclude: str | None = None) -> str:
    """The successful answers under their anonymous labels only (never the target)."""
    parts = [f"## Panelist {a.label}\n\n{a.text.strip()}" for a in answers if not a.error and a.label != exclude]
    return "\n\n".join(parts)


def debate_prompt(question: str, own: PanelAnswer, others: Sequence[PanelAnswer], closing: str = "") -> str:
    """A debate-round prompt: the panelist's own previous answer plus everyone else's (``own`` is
    excluded by label). ``closing`` repeats the task's verdict-line rule."""
    return (
        "You answered the question below as one member of a panel. These are the other panelists' answers "
        "under shuffled labels (their sites are not shown). Say briefly what they got right that you missed "
        "and what they got wrong, then give your revised, complete answer (it replaces your previous one)."
        + (f"\n{closing}" if closing else "")
        + f"\n\n# Question\n\n{question}\n\n# Your previous answer\n\n{own.text.strip()}"
        + f"\n\n# The other answers\n\n{_answers_block(others, exclude=own.label)}"
    )


def _same_target(a: str | None, b: str | None) -> bool:
    """Whether two "provider[:account]" targets name the same site and (when both name one) account."""
    pa, _, aa = (a or "").partition(":")
    pb, _, ab = (b or "").partition(":")
    return bool(pa) and pa.lower() == pb.lower() and (not aa or not ab or aa == ab)


def judge_prompt(question: str, answers: Sequence[PanelAnswer], instructions: str | None = None,
                 judge_target: str | None = None) -> str:
    """The judge's prompt; ``instructions`` (a task's judge_instructions) replace the default job.

    When ``judge_target`` names one of the panelists (the judge is also on the panel), that
    panelist's own answer is left out when another answer remains, to reduce self-preference;
    it is kept when it is the only answer, and a model may still recognise its own answer or style.
    """
    visible = [a for a in answers if not a.error]
    if judge_target:
        others = [a for a in visible if not _same_target(a.target, judge_target)]
        if others:  # keep at least one answer: a sole panelist judging itself is still better than an empty prompt
            visible = others
    n = len(visible)
    job = instructions or (
        "Write the single best answer to the question. Use what the panelists got right, correct what they "
        "got wrong (check their claims against the question and any attached material), and resolve "
        "disagreements explicitly. Then add a short 'Panel notes' section: where they agreed, where they "
        "disagreed, and who was right."
    )
    return (
        f"You are chairing a panel of {n} independent expert{'s' if n != 1 else ''} who answered the question "
        "below. Their answers are labelled Panelist A, B, and so on (their sites are not shown); judge them on "
        "their merits only."
        f"\n\n# Question\n\n{question}\n\n# Panel answers\n\n{_answers_block(visible)}\n\n# Your job\n\n{job}"
    )


async def council(
    llm: "ChatMux",
    question: str,
    targets: Sequence[str],
    *,
    judge: str | None = None,
    rounds: int = 0,
    files: Sequence[str] | None = None,
    task: str | None = None,
    judge_instructions: str | None = None,
    synthesize: bool = True,
    notify: Notify | None = None,
    **ask_kwargs: Any,
) -> CouncilResult:
    """Ask every target independently, run ``rounds`` of labelled debate, then have ``judge``
    (default: the first target) write a synthesis. Failed panelists are reported, not raised.

    Raises only when the arguments are bad or every panelist failed in the first round. ``files``
    go to every panelist and to the judge. The judge runs when more than one panelist answered, or
    when a judge was named. With no judge verdict, ``verdict`` is the panel's most common verdict
    unless that is tied.
    """
    targets = list(dict.fromkeys(t for t in targets if t))  # de-duplicated, order kept
    if not targets:
        raise ValueError("council needs at least one target")
    if len(targets) > len(LABELS):
        raise ValueError(f"at most {len(LABELS)} panelists")
    say = notify or (lambda _m: None)
    labels = list(LABELS[: len(targets)])
    random.shuffle(labels)  # "Panelist A" is not the first target: prompts do not reveal which label is which site
    t = TASKS.get(task or "")
    # the "End with exactly one line: ..." rule (see Task), repeated in debate prompts
    closing = t.instructions.splitlines()[-1] if t and t.verdict_re else ""
    result = CouncilResult(question=question, answers=[], task=task)

    async def ask(target: str, prompt: str, label: str) -> PanelAnswer:
        # never raises: a failure becomes PanelAnswer.error so one site can't sink the council
        try:
            r = await llm.ask(target, prompt, files=files, **ask_kwargs)
        except Exception as exc:  # noqa: BLE001
            return PanelAnswer(label, target, error=f"{type(exc).__name__}: {exc}")
        for w in r.warnings:
            result.warnings.append(f"{target}: {w}")
        return PanelAnswer(label, r.target, r.text, conversation_id=r.conversation_id, verdict=parse_verdict(task, r.text))

    say(f"asking {len(targets)} panelists: {', '.join(targets)}")
    current = list(await asyncio.gather(*(ask(tg, question, lb) for tg, lb in zip(targets, labels))))
    result.rounds.append(current)
    ok = [a for a in current if not a.error]
    if not ok:
        raise ChatMuxError("Every panelist failed:\n  - " + "\n  - ".join(f"{a.target}: {a.error}" for a in current))

    for rnd in range(1, rounds + 1):
        if len(ok) < 2:
            result.warnings.append("debate skipped: fewer than two panelists answered")
            break
        say(f"debate round {rnd}/{rounds}")
        # panelists that already failed are carried along unchanged (_same) so positions stay aligned
        revised = await asyncio.gather(*(
            ask(a.target, debate_prompt(question, a, ok, closing), a.label) if not a.error else _same(a)
            for a in current
        ))
        for old, new in zip(current, revised):
            if new.error and not old.error:
                result.warnings.append(f"Panelist {old.label} ({old.target}) failed in round {rnd}; kept its earlier answer.")
        current = [new if not new.error else old for old, new in zip(current, revised)]
        result.rounds.append(list(revised))  # as returned, failures included (``answers`` holds the kept ones)
        ok = [a for a in current if not a.error]

    result.answers = current
    result.votes = dict(Counter(a.verdict for a in ok if a.verdict))
    if synthesize and (len(ok) > 1 or judge):
        result.judge = judge or targets[0]
        say(f"judge {result.judge} is writing the synthesis")
        instr = judge_instructions or (t.judge_instructions if t else None)
        try:
            r = await llm.ask(result.judge, judge_prompt(question, current, instr, judge_target=result.judge),
                              files=files, **ask_kwargs)
            result.synthesis = r.text
            result.judge_conversation_id = r.conversation_id
            result.verdict = parse_verdict(task, r.text)
        except Exception as exc:  # noqa: BLE001
            result.warnings.append(f"judge {result.judge} failed ({type(exc).__name__}: {exc}); no synthesis.")
    if result.verdict is None and result.votes:
        top = Counter(result.votes).most_common()
        if len(top) == 1 or top[0][1] > top[1][1]:
            result.verdict = top[0][0]  # no judge verdict: the panel's most common one (a plurality, not tied)
    return result


async def _same(a: PanelAnswer) -> PanelAnswer:
    """An awaitable that returns ``a`` unchanged (a placeholder in a gather)."""
    return a


def task_prompt(task: str, text: str = "", options: Sequence[str] | None = None) -> str:
    """The full prompt for a task template.

    ``text`` is the focus for review, the question for decide (``options`` are listed under it),
    the goal for plan and the problem for diagnose. User text is appended after str.format, so
    braces in it are safe.
    """
    t = TASKS.get(task)
    if t is None:
        raise ValueError(f"unknown task {task!r}; choose from {', '.join(TASKS)}")
    text = (text or "").strip()
    if task == "review":
        body = t.instructions.format(focus=f", focusing on: {text}" if text else "")
    elif task == "decide":
        if not text:
            raise ValueError("decide needs the question")
        body = t.instructions.format(focus="") + f"\n\n# Question\n\n{text}"
        if options:
            body += "\n\n# Options\n\n" + "\n".join(f"- {o}" for o in options)
    else:
        if not text:
            raise ValueError(f"{task} needs a description")
        heading = "Goal" if task == "plan" else "Problem"
        body = t.instructions.format(focus="") + f"\n\n# {heading}\n\n{text}"
    return body


async def run_task(
    llm: "ChatMux",
    task: str,
    text: str,
    targets: Sequence[str] | str,
    *,
    judge: str | None = None,
    rounds: int = 0,
    files: Sequence[str] | None = None,
    options: Sequence[str] | None = None,
    notify: Notify | None = None,
    **ask_kwargs: Any,
) -> CouncilResult:
    """Run a task template on one target, or as a council when several targets (or a judge) are given.

    ``targets`` may be a comma-separated string. ``options`` are decide's choices. The single-target
    path still returns a CouncilResult (one answer, no synthesis) so callers handle one shape.
    """
    if isinstance(targets, str):
        targets = [t.strip() for t in targets.split(",") if t.strip()]
    if task == "review" and not files and not text:
        raise ValueError("review needs files to review (or the material in the text)")
    if task == "review" and not files:  # the text is the material itself
        prompt = task_prompt(task) + "\n\n# Material\n\n" + text
    else:
        prompt = task_prompt(task, text, options)
    if len(targets) == 1 and not judge and not rounds:
        r = await llm.ask(targets[0], prompt, files=files, **ask_kwargs)
        ans = PanelAnswer("A", r.target, r.text, conversation_id=r.conversation_id, verdict=parse_verdict(task, r.text))
        return CouncilResult(
            question=prompt, answers=[ans], rounds=[[ans]], task=task, verdict=ans.verdict,
            votes={ans.verdict: 1} if ans.verdict else {}, warnings=list(r.warnings),
        )
    return await council(llm, prompt, targets, judge=judge, rounds=rounds, files=files, task=task, notify=notify, **ask_kwargs)
