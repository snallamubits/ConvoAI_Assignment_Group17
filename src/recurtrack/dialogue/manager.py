"""Dialogue manager: one entry point per user turn (owner: M3).

    handle_turn(state, text)
      1. understand   HybridNLU (M1) with the statement's merchants + current question
      2. pending?     an open clarification is filled from this turn and its request resumed
      3. guards       no statement → ask which one (UC2); missing slot → targeted question
      4. resolve      which charge "it" / "the second one" / "Jio" means (policies)
      5. act          detection (M2), corrections, what-if, summary, export
      6. respond      deterministic template; optional number-checked LLM rephrase
      7. record       turn history + log line (intent, source, latency) + session store

Every handler returns a ``BotReply``; no handler raises for user input. Unexpected
internal errors are caught at the top of ``handle_turn``, logged, and turned into a
polite message (FR9), so the UI never crashes.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

from recurtrack.detection.engine import detect_recurring
from recurtrack.detection.explain import explain_candidate
from recurtrack.detection.ingest import IngestResult, load_statement_bytes, load_statement_path
from recurtrack.detection.monthly import monthly_breakdown, spend_in_month
from recurtrack.dialogue import corrections as corr
from recurtrack.dialogue import policies as pol
from recurtrack.dialogue import responses as resp
from recurtrack.dialogue.responses import BotReply, TextLLM
from recurtrack.dialogue.state import DialogueState, Pending, Slot, Stage, TurnRecord
from recurtrack.dialogue.store import SessionStore
from recurtrack.nlu.hybrid import HybridNLU
from recurtrack.nlu.intents import Entities, Intent, NLUResult, NLUSource
from recurtrack.schemas import CandidateStatus, Frequency

logger = logging.getLogger(__name__)
DEFAULT_STATEMENTS_DIR = Path(__file__).resolve().parents[3] / "data" / "statements"
# Without the LLM, classifier guesses below this are right only ~48 % of the time on the
# eval set (23 turns), so we ask instead of acting. See docs/dev_log.md (Phase 3).
LOW_CONFIDENCE_FLOOR = 0.40
_FORMAT_NAMES = {"csv": "CSV", "markdown": "Markdown"}
HARMLESS_INTENTS = frozenset({Intent.GREET, Intent.HELP, Intent.OUT_OF_SCOPE})

Handler = Callable[[DialogueState, Entities, tuple[str, ...]], BotReply]


class DialogueManager:
    """Stateless service: all conversation memory lives in the ``DialogueState`` passed in."""

    def __init__(
        self,
        nlu: HybridNLU | None = None,
        store: SessionStore | None = None,
        statements_dir: Path = DEFAULT_STATEMENTS_DIR,
        rephraser: TextLLM | None = None,
    ) -> None:
        self.nlu = nlu or HybridNLU()
        self.store = store
        self.statements_dir = statements_dir
        self.rephraser = rephraser
        self._handlers: dict[Intent, Handler] = {
            Intent.LOAD_STATEMENT: self._load_statement,
            Intent.LIST_RECURRING: self._list,
            Intent.CONFIRM_YES: lambda s, e, t: self._confirm(s, t, True),
            Intent.CONFIRM_NO: lambda s, e, t: self._confirm(s, t, False),
            Intent.SET_FREQUENCY: self._set_frequency,
            Intent.CORRECT_AMOUNT: self._correct_amount,
            Intent.MARK_CANCELLED: self._cancel,
            Intent.UNDO: self._undo,
            Intent.EXPLAIN: self._explain,
            Intent.ASK_SPEND: self._ask_spend,
            Intent.WHAT_IF: self._what_if,
            Intent.SHOW_SUMMARY: self._summary,
            Intent.EXPORT: self._export,
            Intent.GREET: self._greet,
            Intent.HELP: lambda s, e, t: BotReply(resp.HELP_TEXT),
            Intent.OUT_OF_SCOPE: self._out_of_scope,
        }

    # ================================================================ public API
    def available_statements(self) -> list[str]:
        """Bundled statement names (file stems), sorted."""
        return sorted(p.stem for p in self.statements_dir.glob("*.csv"))

    def handle_turn(self, state: DialogueState, text: str) -> BotReply:
        """Process one user message and return the assistant's reply. Never raises."""
        start = time.perf_counter()
        nlu: NLUResult | None = None
        try:
            nlu = self.nlu.understand(
                text, state.known_merchants() or None, self._context_hint(state)
            )
            reply = self._dispatch(state, nlu, text)
            reply, rephrase = resp.safe_rephrase(reply, self.rephraser)
        except Exception:  # boundary: never crash the conversation
            logger.exception("turn failed")
            reply, rephrase = (
                BotReply(
                    "Sorry, something went wrong on my side. Your data is "
                    "unchanged; please try again or rephrase."
                ),
                "error",
            )
        self._record(state, text, nlu, reply, start, rephrase)
        return reply

    def load_upload(self, state: DialogueState, data: bytes, filename: str) -> BotReply:
        """Load a CSV the user uploaded in the UI (FR1)."""
        return self._analyse(state, load_statement_bytes(data, filename), Path(filename).stem)

    def load_named(self, state: DialogueState, name: str) -> BotReply:
        """Load a bundled statement by name (sidebar picker or the "statement" slot)."""
        if name not in self.available_statements():
            return BotReply(
                f"I don't have a statement called '{name}'. Available: "
                f"{', '.join(self.available_statements())}."
            )
        return self._analyse(state, load_statement_path(self.statements_dir / f"{name}.csv"), name)

    # ================================================================= dispatch
    def _dispatch(self, state: DialogueState, nlu: NLUResult, raw_text: str) -> BotReply:
        intent, ents = nlu.intent, nlu.entities
        if state.pending is not None:
            resumed = (
                None
                if self._moves_on(state.pending, nlu)
                else self._try_resume(state, intent, ents)
            )
            if resumed is not None:
                return resumed
            state.pending = None  # the user moved on; drop the open question

        if (
            nlu.source is NLUSource.NLP_FALLBACK
            and nlu.confidence < LOW_CONFIDENCE_FLOOR
            and intent not in HARMLESS_INTENTS
        ):
            return BotReply(
                "Sorry, I'm not sure what you mean. Could you rephrase? For example "
                '"yes", "it\'s yearly", "Spotify is ₹199" or "summary". '
                'Say "help" for more.'
            )

        nothing_open = intent in (Intent.CONFIRM_YES, Intent.CONFIRM_NO) and not state.queue
        if nothing_open and state.has_statement and not ents.merchants and not ents.has_reference:
            return BotReply(
                "There is nothing waiting for confirmation right now. "
                'Say "summary" to see your totals.'
            )

        if intent in pol.NEEDS_STATEMENT and not state.has_statement:
            if ents.statement:
                self.load_named(state, ents.statement)
            else:
                state.stage = Stage.NEED_STATEMENT
                state.pending = Pending(Slot.STATEMENT, intent, ents)
                return BotReply(
                    "I need a statement first. Which one should I use: "
                    f"{', '.join(self._samples())}? Or upload a CSV in the sidebar."
                )
        return self._run(state, intent, ents, raw_text, confirm_first=nlu.needs_confirmation)

    def _run(
        self,
        state: DialogueState,
        intent: Intent,
        ents: Entities,
        raw_text: str = "",
        forced: tuple[str, ...] | None = None,
        confirm_first: bool = False,
    ) -> BotReply:
        """Slot check, reference resolution, then the intent handler.

        ``confirm_first`` (an LLM-proposed state change without a cue word): resolve the
        targets, then ask a yes/no question instead of applying the change.
        """
        slot = pol.missing_slot(intent, ents)
        if slot is not None:
            state.pending = Pending(slot, intent, ents)
            return BotReply(self._slot_question(slot))

        targets: tuple[str, ...] = ()
        if forced is not None:
            targets = forced
        elif state.has_statement and pol.continues_previous(state, intent, ents, raw_text):
            targets = (state.focus,)  # type: ignore[assignment]
        elif state.has_statement and intent in self._TARGETED:
            unknown = self._unknown_mentions(state, raw_text)
            res = pol.resolve_targets(state, intent, ents, unknown)
            if res.unknown_merchants:
                return BotReply(
                    f"I don't see {', '.join(res.unknown_merchants)} in the "
                    f"{state.statement} statement. Which charge do you mean?"
                )
            if res.options:
                return self._ask_which(state, intent, ents, res.options)
            targets = res.targets
        if confirm_first and intent in self._ACTION_WORDING:
            return self._ask_confirm_action(state, intent, ents, targets)
        return self._handlers[intent](state, ents, targets)

    # How the yes/no question words each state-changing intent.
    _ACTION_WORDING = {
        Intent.MARK_CANCELLED: "mark {} as cancelled",
        Intent.CONFIRM_YES: "confirm {} as a recurring charge",
        Intent.CONFIRM_NO: "mark {} as not recurring",
    }

    def _ask_confirm_action(
        self, state: DialogueState, intent: Intent, ents: Entities, targets: tuple[str, ...]
    ) -> BotReply:
        """Ask before applying a change the user's words did not spell out."""
        if not targets:
            return BotReply(
                "Sorry, I'm not sure which charge you mean. Could you name it? "
                'For example "cancel Netflix".'
            )
        names = " and ".join(resp.label(state.candidates[c]) for c in targets)
        state.pending = Pending(Slot.CONFIRM_ACTION, intent, ents, targets)
        state.focus = targets[0]
        action = self._ACTION_WORDING[intent].format(names)
        return BotReply(f"Just to check: {action}? (yes/no)")

    _TARGETED = frozenset(
        {
            Intent.CONFIRM_YES,
            Intent.CONFIRM_NO,
            Intent.SET_FREQUENCY,
            Intent.CORRECT_AMOUNT,
            Intent.MARK_CANCELLED,
            Intent.EXPLAIN,
            Intent.ASK_SPEND,
            Intent.WHAT_IF,
        }
    )

    # Intents a bare answer to "which one?" / "what amount?" can be read as: "2" and "139"
    # classify as correct_amount at 0.99, so these never count as a new request.
    _ANSWER_LIKE = frozenset({Intent.CORRECT_AMOUNT, Intent.CONFIRM_YES, Intent.CONFIRM_NO})

    def _moves_on(self, pending: Pending, nlu: NLUResult) -> bool:
        """True when this turn is clearly a new request, not an answer to the open question.

        Live test: after "which one: Cult.fit or Spotify?", the user typed "what if I cancel
        Netflix and Spotify?" and it was taken as the answer "Spotify" (a correction was
        applied). A confident (NLP or LLM, not fallback) intent that differs from the open
        question's and is not answer-like now drops the question instead. The statement
        slot is excluded: "salaried" is a confident load_statement, and it IS the answer.
        """
        return (
            pending.slot in (Slot.CANDIDATE, Slot.AMOUNT, Slot.FREQUENCY)
            and nlu.source is not NLUSource.NLP_FALLBACK
            and nlu.intent is not pending.intent
            and nlu.intent not in self._ANSWER_LIKE
        )

    def _try_resume(self, state: DialogueState, intent: Intent, ents: Entities) -> BotReply | None:
        """Fill the open clarification from this turn; None if this turn does not answer it."""
        p = state.pending
        assert p is not None
        if p.slot is Slot.CONFIRM_ACTION:
            if intent is Intent.CONFIRM_YES and not ents.merchants:
                state.pending = None
                return self._run(state, p.intent, p.entities, forced=p.options)
            if intent is Intent.CONFIRM_NO and not ents.merchants:
                state.pending = None
                return BotReply("OK, I haven't changed anything.")
            return None  # the user said something else: drop the question
        if p.slot is Slot.STATEMENT and ents.statement:
            state.pending = None
            loaded = self.load_named(state, ents.statement)
            if (
                p.intent in (Intent.LOAD_STATEMENT, Intent.LIST_RECURRING)
                or not state.has_statement
            ):
                return loaded  # the analysis reply already lists the charges
            follow = self._run(state, p.intent, p.entities)
            return BotReply(
                f"{loaded.text}\n\n{follow.text}", follow.table or loaded.table, follow.attachment
            )
        if p.slot is Slot.AMOUNT and ents.amount is not None:
            state.pending = None
            return self._run(state, p.intent, p.entities.model_copy(update={"amount": ents.amount}))
        if p.slot is Slot.FREQUENCY and ents.frequency is not None:
            state.pending = None
            return self._run(
                state, p.intent, p.entities.model_copy(update={"frequency": ents.frequency})
            )
        if p.slot is Slot.CANDIDATE:
            choice = pol.pick_from_options(p.options, state, ents)
            if choice is not None:
                state.pending = None
                return self._run(state, p.intent, p.entities, forced=(choice,))
            if pol.bare_position(ents) is not None:
                # "7" with two options: re-ask instead of applying ₹7 to something else
                return BotReply(
                    f"Please reply with a number from 1 to {len(p.options)}, or the name.",
                    options=p.options,
                )
        return None

    # ============================================================ load & analyse
    def _analyse(self, state: DialogueState, result: IngestResult, name: str) -> BotReply:
        """Run detection on an ingested statement and start the confirmation loop."""
        if not result.ok:
            errors = "".join(
                f"\n- line {e.line}: {e.code.value} ({e.detail})" for e in result.row_errors[:5]
            )
            return BotReply(
                f"I couldn't use {result.source}: {result.fatal_error}.{errors}\n"
                "Expected columns: date, description, amount, txn_id, type."
            )
        detection = detect_recurring(result.transactions)
        dates = [t.date for t in result.transactions]
        state.statement, state.period = name, (min(dates), max(dates))
        state.candidates = {c.candidate_id: c for c in detection.candidates}
        state.queue = [c.candidate_id for c in detection.ambiguous]
        state.undo_stack, state.pending = [], None
        state.focus = state.current_question
        state.last_listed = list(state.candidates)
        state.stage = Stage.CONFIRMING if state.queue else Stage.SUMMARY
        reply = resp.analysis_reply(
            name,
            list(detection.candidates),
            len(result.transactions),
            len(result.row_errors),
            self._question_candidate(state),
        )
        if result.row_errors:
            shown = "".join(f"\n- line {e.line}: {e.code.value}" for e in result.row_errors[:6])
            reply = BotReply(reply.text + f"\n\nSkipped rows:{shown}", reply.table)
        return reply

    # ================================================================= handlers
    def _load_statement(self, state: DialogueState, ents: Entities, _t: tuple) -> BotReply:
        if ents.statement:
            return self.load_named(state, ents.statement)
        state.pending = Pending(Slot.STATEMENT, Intent.LOAD_STATEMENT, ents)
        return BotReply(
            f"Which statement: {', '.join(self._samples())}? "
            "You can also upload a CSV in the sidebar."
        )

    def _list(self, state: DialogueState, _e: Entities, _t: tuple) -> BotReply:
        shown = [c for c in state.candidates.values() if c.status is not CandidateStatus.REJECTED]
        state.last_listed = [c.candidate_id for c in shown]
        text = f"Recurring charges in the {state.statement} statement:"
        if state.current_question:
            q = state.candidates[state.current_question]
            state.focus = q.candidate_id
            text += f"\n\nStill to confirm ({len(state.queue)}): {resp.question_for(q)}"
        return BotReply(text, table=resp.candidate_rows(shown))

    def _confirm(self, state: DialogueState, targets: tuple[str, ...], yes: bool) -> BotReply:
        cid = targets[0]
        return self._after_change(state, corr.confirm(state, cid, yes), cid)

    def _set_frequency(self, state: DialogueState, ents: Entities, targets: tuple) -> BotReply:
        cid = targets[0]
        assert ents.frequency is not None
        return self._after_change(state, corr.set_frequency(state, cid, ents.frequency), cid)

    def _correct_amount(self, state: DialogueState, ents: Entities, targets: tuple) -> BotReply:
        cid = targets[0]
        assert ents.amount is not None
        problem = pol.amount_problem(ents.amount)
        if problem:
            state.pending = Pending(
                Slot.AMOUNT, Intent.CORRECT_AMOUNT, ents.model_copy(update={"amount": None}), (cid,)
            )
            state.focus = cid
            return BotReply(
                f"{problem}. What is the correct amount for {resp.label(state.candidates[cid])}?"
            )
        return self._after_change(state, corr.set_amount(state, cid, ents.amount), cid)

    def _cancel(self, state: DialogueState, _e: Entities, targets: tuple) -> BotReply:
        return self._after_change(state, corr.cancel(state, targets), targets[-1])

    def _undo(self, state: DialogueState, _e: Entities, _t: tuple) -> BotReply:
        change = corr.undo(state)
        if change is None:
            return BotReply("There is nothing to undo.")
        reply = resp.change_reply(change, self._question_candidate(state), len(state.queue))
        return BotReply(reply.text.replace("Done: undid", "Undone:"), rephrasable=False)

    def _explain(self, state: DialogueState, _e: Entities, targets: tuple) -> BotReply:
        cid = targets[0]
        state.focus = cid
        return BotReply("\n".join(explain_candidate(state.candidates[cid])))

    def _ask_spend(self, state: DialogueState, ents: Entities, targets: tuple) -> BotReply:
        chosen = [state.candidates[c] for c in targets]
        if ents.month is None:
            if not chosen:
                return self._summary(state, ents, ())
            c = chosen[0]
            state.focus = c.candidate_id
            monthly = resp.money(corr.monthly_equivalent(c.typical_amount, c.frequency))
            per_month = "" if c.frequency is Frequency.MONTHLY else f", which is {monthly} a month"
            return BotReply(
                f"{resp.label(c)} costs {resp.per(c)}{per_month}.",
                rephrasable=True,
            )
        ym = pol.resolve_month_year(ents.month, ents.year, state.period)
        if ym is None:
            start, end = state.period  # type: ignore[misc]
            return BotReply(
                f"The {state.statement} statement only covers {start:%B %Y} to "
                f"{end:%B %Y}, so I can't tell. Which month in that range?"
            )
        year, month = ym
        pool = chosen or state.with_status(CandidateStatus.DETECTED, CandidateStatus.CONFIRMED)
        amount = sum((spend_in_month(c.evidence, year, month) for c in pool), Decimal("0.00"))
        txn_ids = [
            tid
            for c in pool
            for tid, d in zip(c.evidence.txn_ids, c.evidence.dates, strict=True)
            if (d.year, d.month) == (year, month)
        ]
        if chosen:
            state.focus = chosen[0].candidate_id
        return resp.spend_reply(
            chosen[0] if len(chosen) == 1 else None, year, month, amount, txn_ids
        )

    def _what_if(self, state: DialogueState, _e: Entities, targets: tuple) -> BotReply:
        return resp.what_if_reply(corr.what_if(state, targets), state.candidates)

    def _summary(self, state: DialogueState, _e: Entities, _t: tuple) -> BotReply:
        if not state.queue:
            state.stage = Stage.SUMMARY
        return resp.summary_reply(
            monthly_breakdown(state.candidates.values()),
            state.with_status(CandidateStatus.AMBIGUOUS),
            state.with_status(CandidateStatus.CANCELLED),
        )

    def _export(self, state: DialogueState, ents: Entities, _t: tuple) -> BotReply:
        fmt = ents.export_format or "csv"
        breakdown = monthly_breakdown(state.candidates.values())
        attachment = resp.export_attachment(breakdown, fmt, state.statement or "statement")
        note = (
            f" Not included: {resp.plural(len(state.queue), 'unconfirmed charge')}."
            if state.queue
            else ""
        )
        return BotReply(
            f"Here is your summary as {_FORMAT_NAMES[fmt]} ({len(breakdown.lines)} charges, "
            f"{resp.money(breakdown.total)} a month).{note}",
            attachment=attachment,
        )

    def _greet(self, state: DialogueState, _e: Entities, _t: tuple) -> BotReply:
        if state.has_statement:
            return BotReply(
                f"Hello again! We're working on the {state.statement} statement. "
                "Ask for a summary, or keep confirming charges."
            )
        return BotReply(
            "Hello! I find recurring charges in your bank statement. "
            f"Pick a sample ({', '.join(self._samples())}) or upload a CSV."
        )

    def _out_of_scope(self, state: DialogueState, _e: Entities, _t: tuple) -> BotReply:
        return BotReply(
            "I can only help with recurring charges in your statement: finding "
            "them, confirming them, totals, corrections and export. "
            'Say "help" for examples.'
        )

    # ================================================================== helpers
    def _after_change(self, state: DialogueState, change: corr.Change, cid: str) -> BotReply:
        """Report a change and move the confirmation loop on."""
        state.focus = state.current_question or cid
        next_q = self._question_candidate(state)
        reply = resp.change_reply(change, next_q, len(state.queue))
        if (
            next_q is None
            and state.stage is Stage.SUMMARY
            and change.fields
            and any(f.field == "status" for f in change.fields)
            and not state.queue
        ):
            reply = BotReply(
                reply.text + resp.all_confirmed_suffix(change.total_after), rephrasable=False
            )
        return reply

    def _question_candidate(self, state: DialogueState):
        """The candidate to ask about next, or None."""
        cid = state.current_question
        return state.candidates[cid] if cid else None

    def _ask_which(
        self, state: DialogueState, intent: Intent, ents: Entities, options: tuple[str, ...]
    ) -> BotReply:
        state.pending = Pending(Slot.CANDIDATE, intent, ents, options)
        state.last_listed = list(options)
        return BotReply(
            "Which one do you mean?\n"
            + resp.numbered(options, state.candidates)
            + "\n(Reply with the number, name or amount.)",
            options=options,
        )

    def _unknown_mentions(self, state: DialogueState, text: str) -> tuple[str, ...]:
        """Merchants named in the text that have no candidate in this statement."""
        known = state.known_merchants()
        return tuple(m for m in self.nlu.normaliser.find_in_text(text) if m not in known)

    def _samples(self) -> list[str]:
        return [n for n in self.available_statements() if not n.startswith("edge_")]

    @staticmethod
    def _slot_question(slot: Slot) -> str:
        return {
            Slot.AMOUNT: "What is the correct amount? (e.g. ₹199)",
            Slot.FREQUENCY: "How often is it charged: weekly, monthly, quarterly or yearly?",
        }.get(slot, "Could you say a bit more?")

    def _context_hint(self, state: DialogueState) -> str | None:
        """Short description of the open question, for the LLM prompt."""
        if state.pending is not None:
            return f"bot asked the user for: {state.pending.slot.value}"
        if state.current_question:
            c = state.candidates[state.current_question]
            return f"bot asked whether {resp.label(c)} ({resp.per(c)}) is a recurring charge"
        return None

    def _record(
        self,
        state: DialogueState,
        text: str,
        nlu: NLUResult | None,
        reply: BotReply,
        start: float,
        rephrase: str,
    ) -> None:
        """Turn history, one structured log line, and persistence."""
        latency = round((time.perf_counter() - start) * 1000, 2)
        intent = nlu.intent.value if nlu else "error"
        source = nlu.source.value if nlu else "error"
        state.record_turn(
            TurnRecord(
                text[:500], intent, source, nlu.confidence if nlu else 0.0, latency, reply.text
            )
        )
        logger.info(
            "turn session=%s intent=%s source=%s conf=%.2f nlu_ms=%.1f total_ms=%.1f "
            "stage=%s rephrase=%s chars=%d",
            state.session_id,
            intent,
            source,
            nlu.confidence if nlu else 0.0,
            nlu.latency_ms if nlu else 0.0,
            latency,
            state.stage.value,
            rephrase,
            len(text),
        )
        if self.store is not None:
            self.store.save(state)
