"""QueueRouter: an OpenAI-compatible proxy that queues instead of exceeding the upstreams'
concurrency limits."""

from __future__ import annotations

import asyncio
import base64
import collections
import contextlib
import dataclasses
import difflib
import functools
import hashlib
import hmac
import json
import logging
import math
import os
import random
import signal
import sys
import time
import urllib.parse
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Iterable, Iterator, Mapping
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

import httpx
from cryptography.fernet import InvalidToken
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from starlette.background import BackgroundTask

from . import (
    __version__,
    answer_check,
    answer_rules,
    anthropic_api,
    claude,
    content_log,
    levelcheck,
    metrics,
    modelcheck,
    ranking,
    responses_api,
    structured,
    tracing,
    websearch,
)
from . import compaction as compaction_mod
from . import costs as costs_mod
from . import council as council_mod
from . import cron as cron_mod
from . import edits as edits_mod
from . import jobs as jobs_mod
from . import mcp as mcp_mod
from . import media as media_mod
from . import rule_maker as rule_maker_mod
from . import taggers as taggers_mod
from . import thinking as thinking_mod
from . import tools as tools_mod
from . import voices as voices_mod
from .admin import AdminContext, mount_admin
from .agents import Run, Runs, parse_tags, request_fingerprint, run_key
from .alerts import Alerts
from .auth import AuthGuard, client_ip, find_client, how_long, ip_in, presented_key
from .backup import MAX_UPLOAD_BYTES, auto_backup
from .bodylimit import BodyLimit
from .catalog import Catalogs, fetch_models, parse_filter
from .circuit import Circuits
from .compaction import Plans
from .compaction import compact as compact_request
from .config import PRIORITIES, Bootstrap, ClientKey, ClientPolicy, Settings
from .fallback import Replay, answer_of, hold_answer, is_policy_error, is_refusal, sniff_stream
from .limits import OVERFLOW_STATUS, ModelLimits, error_message, output_limit_of, overflow_body, overflow_of
from .names import EVERY, SEPARATOR, PublicIds, providers, public_ids
from .opencode import (
    DEFAULT_OUTPUT,
    PLUGIN_HEADER,
    PLUGIN_PATH,
    listed_output,
    model_limits,
    plugin_fingerprint,
    plugin_source,
    provider_config,
    wellknown_manifest,
)
from .params import (
    CHARS_PER_TOKEN,
    apply_rules,
    estimate_prompt_tokens,
    fit_output,
    parse_rules,
    requested_output,
    too_long,
)
from .presets import FAST_PREFIX, is_synthetic, unfast
from .pricing import (
    DEFAULT_MIX,
    MIX_DAYS,
    Price,
    PriceCatalog,
    blended_price,
    price_text,
    resolve,
    token_cost,
    token_mix,
)
from .quotas import MonthlyUsage, month_of, over_quota, quota_share, seconds_to_next_month
from .ratelimit import RateLimiter
from .sessions import session_key
from .slots import LANE_NAMES, LANES, Candidate, SlotQueue
from .state import MODES, Target, load_snapshot, open_store
from .stats import Stats
from .store import DataDirError, hash_key
from .upstream import (
    BUSY_STATUS,
    FAILURE_STATUS,
    AnswerEnd,
    UsageChunkFilter,
    UsageSniffer,
    claude_headers,
    client_identity,
    describe_429,
    finish_reason_from_body,
    outgoing_user_agent,
    response_headers,
    retry_delay,
    upstream_headers,
    usage_from_body,
)

log = logging.getLogger("queuerouter")

# What the request being served was made for: the alias (or model) its app asked for. Set where an app's request is
# let in; the calls QueueRouter makes for it (taggers, summaries, council members, prompt edits) run in its context,
# or one copied from it (their tasks, the streamed answer), and are counted under that name (requests.alias, Usage).
MADE_FOR: ContextVar[str | None] = ContextVar("made_for", default=None)


@contextlib.contextmanager
def made_for(name: str | None) -> Iterator[None]:
    """QueueRouter's own calls in this block count under ``name`` (work done outside a request: an idle summary, a
    rule maker); None: under their own model's name."""
    token = MADE_FOR.set(name)
    try:
        yield
    finally:
        MADE_FOR.reset(token)


HEALTH_INTERVAL_S = 30
IDLE_AFTER_S = 45  # a conversation this quiet gets its summary updated in the background (summarise mode)
# Headers of the original request not passed on to the requests QueueRouter makes for it.
_NOT_INHERITED = {"authorization", "x-api-key", "cookie", "host", "content-length", "content-type", "accept-encoding"}
HISTORY_POINTS, HISTORY_EVERY_S = 1800, 1  # dashboard chart: 30 minutes, one point per second
QUOTA_BLOCK_S = 3600  # how long an upstream whose quota ran out is skipped for that model (unless it says)
OUT_OF_CREDIT_STATUS = 402  # the account is out of credit (Refuseless, OpenRouter): handled as a used-up quota
PER_M_PRICES = ("input_per_m", "output_per_m", "cached_input_per_m")  # a model list's prices per million (Refuseless)
ADMIN_MAX_BODY = 4 * 1024 * 1024  # admin forms and the Playground (the restore upload has its own limit)
CONTENT_CAPTURE_MAX = 16 * 1024 * 1024  # streamed reply bytes kept for content logging (cut later)
MAX_FORWARDS = 8  # aliases one request may be forwarded through (the editor refuses loops; this ends any other)
EDIT_RESULT_DAYS = 30  # a prompt edit's kept rewrite unused this long is deleted (made again when needed)
SPOTS_AT_ONCE = 4  # spot checks of one alias running at once (more are skipped: they only measure its rules)
CATALOG_MAX_AGE_S = 3600


def error_body(message: str, status: int, kind: str = "queuerouter_error") -> dict:
    return {"error": {"message": message, "type": kind, "code": status}}


def error_response(message: str, status: int, kind: str = "queuerouter_error", **headers: str) -> JSONResponse:
    return JSONResponse(error_body(message, status, kind), status_code=status, headers=headers or None)


def odd_path(path: str) -> bool:
    """Dot segments (or backslashes) would let a /v1/ path reach other paths on the provider."""
    path = urllib.parse.unquote(path)  # once more: "%252e%252e" arrives as "%2e%2e", which servers may decode
    return "\\" in path or any(part in (".", "..") for part in path.split("/"))


def one_line(text: str) -> str:
    """Provider text for an SSE comment line: a line break would end the comment."""
    return " ".join(str(text).split())


def header_value(text: str) -> str:
    """Client-supplied text made safe for a response header (no line breaks or other control characters)."""
    return "".join(ch for ch in text if ch.isprintable() and ord(ch) < 256)[:200]


# ends whatever event the upstream left half-sent, so an error added mid-stream parses as its own event
SEARCH_RESULTS = 8  # results per web search QueueRouter runs for Claude's web search tool
DEFAULT_SEARCHES, MAX_SEARCHES = 5, 10  # searches per message: without the tool's max_uses, and at most
MID_STREAM = b"\n\n"
KEEPALIVE = b": keep-alive\n\n"  # an SSE comment: apps skip it, but it shows the stream is alive


def sse_error(message: str, status: int, kind: str = "upstream_error") -> bytes:
    return b"data: " + json.dumps(error_body(message, status, kind)).encode() + b"\n\ndata: [DONE]\n\n"


MIX_REFRESH_S = 86_400


def stopped_at(fields: dict, answered: bool = False) -> str:
    """How far a request had got when its app went away."""
    if fields["queue_ms"] is None:
        return "in queue"
    if fields["ttft_ms"] is None:
        return "before first byte"
    return "after answer" if answered else "mid-answer"


class RequestLog:
    """Collects one request's metadata; emitted as a single JSON log line at the end."""

    def __init__(self, request_id: str, method: str, path: str, ip: str) -> None:
        self.started = time.monotonic()
        self.content: tuple[bytes, bytes] | None = None  # (request, reply) when content logging is on
        self.edit_detail: dict | None = None  # with content logging on: the system prompt before and after edits
        self.fields: dict = {
            "id": request_id,
            "method": method,
            "path": path,
            "ip": ip,
            "client": None,
            "priority": None,
            "session": None,
            "model": None,
            "alias": None,  # a call of QueueRouter's own: what the request it works for asked for (MADE_FOR)
            "upstream": None,
            "stream": False,
            "status": None,
            "outcome": None,
            "position": 0,
            "queue_ms": None,
            "upstream_ms": None,
            "retries": 0,
            "prompt_tokens": None,
            "completion_tokens": None,
            "cached_tokens": None,
            "cache_write_tokens": None,  # of the prompt tokens, written to the provider's cache (Claude: billed extra)
            "finish_reason": None,
            "stopped": None,  # cancelled: how far it had got ("in queue", "mid-answer"...)
            "fallback": None,  # why it moved on to the alias's next model ("a -> b (reason)"; several: "; ")
            "answer_check": None,  # what the alias's answer check said, per model checked (app/taggers.py)
            "answer_tags": None,  # the tags its answers got, "a,b" (its rules' and taggers')
            "thinking": None,  # its thinking level, lowered to one the model has ("max → high (…)")
            "via": None,  # forwarded from alias to alias: the way it came ("a → b"; the app asked for a)
            "edits": None,  # what its prompt edits did, as JSON (app/edits.py Outcome.summary)
            "tags": None,
            "run": None,
            "target_model": None,
            "error": None,  # why it failed or was retried (e.g. the provider's 429 message)
            "ttft_ms": None,  # from arrival to the first byte of the answer (what the user waits for)
            "user_agent": None,  # the calling app, as it identifies itself
            "sent_user_agent": None,  # what the provider saw instead, when changed by a User-Agent rule
            "fast": None,  # 1: sent to Synthetic as fast:<model> (an alias's fast mode)
            "media_cost": None,  # USD: what an image or video it made cost (app/media.py), per image or second
            "media_units": None,  # what it made, as shown: "2 × 1024*1024", "5 s at 720P"
            "images": None,  # how many images it made
            "video_seconds": None,  # a finished video: its length
            "speech_characters": None,  # text to speech: the characters spoken
            "audio_seconds": None,  # transcription: the seconds of audio heard
            "compaction": None,  # e.g. "trim 812k -> 402k": the conversation was shrunk to fit (app/compaction.py)
            "council": None,  # e.g. "pick 2/3: GLM-4.7": what a model council did (app/council.py)
            "client_headers": None,  # what the app sent about itself (app/upstream.py client_identity)
            "role": None,  # e.g. "council member 1/2", "council judge", "summary": made by QueueRouter for...
            "parent": None,  # ...this request (its id)
            "timeline": None,  # council / orchestrator: [[seconds, note], ...] (Requests > trace page)
            # The provider's own timings, streamed requests only, in ms from when the (last) attempt was sent:
            "headers_ms": None,  # its response started (time spent in the provider's own queue)
            "first_token_ms": None,  # first generated token, thinking included (prefill)
            "answer_ms": None,  # first token of the answer itself, after any thinking
            "tokens_per_s": None,  # output speed from the first token to the last
            "stall_ms": None,  # longest pause between tokens
            "backoff_ms": None,  # waited before retries (429s, errors), any request
        }
        self.sent_at: float | None = None  # monotonic: the current attempt went to the provider

    def finish(self, stats: Stats, **fields) -> None:
        self.fields.update(fields)
        self.fields["total_ms"] = round((time.monotonic() - self.started) * 1000)
        f = self.fields
        stats.record(
            f["outcome"],
            f["queue_ms"],
            f["upstream_ms"],
            f["retries"],
            f["prompt_tokens"],
            f["completion_tokens"],
            client=f["client"],  # None: no client (a refused key)
        )
        stats.learn_ratio(f["target_model"] or f["model"], f.get("estimate"), f["prompt_tokens"])
        if f.get("ttft_ms") is not None and f["outcome"] == "done":
            stats.ttft_hist.observe(f["ttft_ms"] / 1000)
        entry = {**f, "ts": time.time()}
        stats.recent.append(entry)
        if stats.sink:
            stats.sink(entry)
        if (self.content is not None or self.edit_detail) and stats.content_sink:
            request, reply = self.content or (b"", b"")
            stats.content_sink(f["id"], f["client"] or "default", request, reply, self.edit_detail)
        log.info(json.dumps(f))


def note_backoff(rlog: RequestLog, event: Backoff) -> None:
    """Time spent waiting to retry (a 429, an error), added up per request."""
    rlog.fields["backoff_ms"] = (rlog.fields["backoff_ms"] or 0) + round(event.delay * 1000)


def add_note(rlog: RequestLog, field: str, note: str) -> None:
    """``note`` after what ``field`` already says (a request that falls back twice, or is checked twice)."""
    current = rlog.fields.get(field)
    rlog.fields[field] = f"{current}; {note}" if current else note


def add_tags(rlog: RequestLog, names: Iterable[str]) -> None:
    """Tags an answer got, after those the request's answers already got (each once)."""
    have = [t for t in (rlog.fields.get("answer_tags") or "").split(",") if t]
    rlog.fields["answer_tags"] = ",".join(dict.fromkeys([*have, *names])) or None


@dataclass
class Admission:
    """Everything needed to queue and send one request."""

    request_id: str
    client: str
    lane: int
    session: str | None
    candidates: tuple[Candidate, ...]
    method: str
    path: str
    query: str
    headers: dict[str, str]
    body: bytes
    rlog: RequestLog
    hints: dict[str, str]
    policy: ClientPolicy = ClientPolicy()
    deadline: float | None = None  # monotonic time by which the whole request must finish
    steps: tuple[Step, ...] = ()  # alias fallback chain (first = primary); empty = just this request
    triggers: frozenset[str] = frozenset()
    run: Run | None = None  # agent run this request belongs to (budgets, loop detection)
    log_request: bytes | None = None  # set when the client has content logging on
    strip_usage: bool = False  # QueueRouter asked for the usage chunk, the app didn't: not passed on
    # [first enqueued at, its seq, seconds waited in the queue so far]: shared by the fallback steps (replace()
    # copies the list's reference), so a step queues where the request first did and its waits add up
    place: list = dataclasses.field(default_factory=list)
    check: Check | None = None  # the alias checks plain-text answers (app/answer_check.py)
    hop: Hop | None = None  # after its own models, the request goes on to another alias (Forward)
    forward: Callable[[Hop, str, list], Awaitable[Response]] | None = None  # serves it there (see serve)
    fast: bool = False  # this step goes to Synthetic in fast mode (Step.fast)
    raw: bool = False  # sent as it is: no provider rules, no fitting or translating of a thinking level (a level test)
    priced: bool = False  # an app's own chat request: its answer says what it cost (usage.cost, app/costs.py)

    def expired(self) -> bool:
        return self.deadline is not None and time.monotonic() >= self.deadline


@dataclass(frozen=True)
class Check:
    """An alias's answer check: its rules (app/answer_rules.py), then its taggers if it has any (app/taggers.py),
    as which client (the taggers' requests are made as that client), and which answer types it reads."""

    client: ClientKey
    rules: tuple[answer_rules.Rule, ...] = ()  # on and watching, in order
    kinds: tuple[str, ...] = answer_rules.DEFAULT_ANSWER_KINDS
    chain: tuple[taggers_mod.Link, ...] = ()  # its taggers, in order (none: rules only)
    tags: Mapping[int, taggers_mod.Tag] = dataclasses.field(default_factory=dict)  # every tag, by id
    when: str = "undecided"  # the taggers read every answer no rule decided, or only those a rule sends to them
    spot: int = 0  # % of the answers decided without the taggers that they read too, in the background
    alias_id: int | None = None
    learn: str = "off"  # its rule maker: answers the taggers decided are kept for it unless "off"

    @property
    def whole(self) -> bool:
        """It reads whole answers (taggers, or a rule that looks anywhere); else only their start."""
        return bool(self.chain) or any(rule.whole for rule in self.rules)

    @property
    def taggers(self) -> dict[int, taggers_mod.Tagger]:
        return {link.tagger.id: link.tagger for link in self.chain}


@dataclass(frozen=True)
class Step:
    """One model in an alias's fallback chain."""

    model: str
    candidates: tuple[Candidate, ...]
    body: bytes
    compaction: str | None = None  # what compaction did to this step's request (shown on the Requests page)
    estimate: int | None = None  # estimated prompt tokens of ``body`` (compared with the provider's count)
    fast: bool = False  # to Synthetic as fast:<model> (an alias's fast mode); the same model as it is follows it


@dataclass
class FellBack:
    """Moving on to the next model in the chain."""

    from_model: str
    to_model: str
    reason: str


@dataclass
class Checking:
    """An answer is held back while it comes or is checked: a keep-alive is due (``note``: say what's happening)."""

    note: str | None = None


@dataclass(frozen=True)
class Hop:
    """Where a request goes on when it's forwarded: ``alias``'s list from ``start`` (0: into it, later: back to an
    alias that forwarded, after the alias it forwarded to), then ``then``, the same for the aliases around it."""

    alias: str
    start: int = 0
    then: tuple[tuple[str, int], ...] = ()


@dataclass
class Forward:
    """The alias's own models are done: the request goes on as one for another alias (``hop``)."""

    hop: Hop


# Events from the attempt loop to the response writers.
@dataclass
class Queued:
    position: int


@dataclass
class Waiting:
    position: int
    waited_s: float


@dataclass
class Backoff:
    delay: float
    attempt: int
    reason: str


@dataclass
class Got:
    response: httpx.Response
    target: Target


@dataclass
class Failed:
    status: int
    message: str
    kind: str = "upstream_error"


def create_app(
    bootstrap: Bootstrap, seed: Settings | None = None, transport: httpx.AsyncBaseTransport | None = None
) -> FastAPI:
    """Build the app. ``seed`` is imported into the database only on the very first start."""
    logging.basicConfig(level=bootstrap.log_level, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # our own request log covers upstream calls

    store = open_store(bootstrap, seed)
    snapshot = load_snapshot(store)
    stats = Stats()
    catalogs = Catalogs()
    context_sizes = ModelLimits()  # context sizes set by hand or learned from overflow errors
    context_sizes.load(store.list_model_limits())
    plans = Plans()  # trim plans per conversation and model (app/compaction.py)
    summaries = Plans()  # summarise mode: the summary per conversation
    notebooks = Plans()  # orchestrator: its notebook (plan, findings) per conversation
    summary_locks: collections.defaultdict[str, asyncio.Lock] = collections.defaultdict(asyncio.Lock)
    summary_users: collections.Counter[str] = collections.Counter()  # so finished conversations' locks go

    @contextlib.asynccontextmanager
    async def summary_lock(key: str):
        """One summariser per conversation; the lock is forgotten once nobody holds or waits for it."""
        summary_users[key] += 1
        try:
            async with summary_locks[key]:
                yield
        finally:
            summary_users[key] -= 1
            if not summary_users[key]:
                del summary_users[key]
                summary_locks.pop(key, None)

    prices = PriceCatalog(os.path.join(bootstrap.data_dir, "models-dev-prices.json"))
    prices.load_file()
    scores = ranking.Scores(os.path.join(bootstrap.data_dir, "model-scores.json"))  # strength, for opencode
    scores.load_file()
    # OpenRouter's public model list (no key): thinking levels by model name, and index scores without a key
    reference = thinking_mod.Reference(os.path.join(bootstrap.data_dir, "openrouter-models.json"))
    reference.load_file()
    voices = voices_mod.Voices(os.path.join(bootstrap.data_dir, "qwen-voices.json"))  # of Qwen's speech models
    voices.load()
    reference_scores = ranking.Scores()  # the index from the reference list, used while there's no key
    circuits = Circuits()
    alerts = Alerts(store, lambda: app.state.client, lambda: snapshot.names)
    guard = AuthGuard(snapshot.settings.auth_fail_limit, snapshot.settings.auth_block_s)

    def available(upstream_id: int) -> bool:
        target = snapshot.upstreams.get(upstream_id)
        return target is not None and target.usable and circuits.allows(upstream_id)

    def synthetic_upstream(upstream_id: int) -> bool:
        """It is Synthetic (where an alias's fast mode applies)."""
        target = snapshot.upstreams.get(upstream_id)
        return target is not None and is_synthetic(target.upstream.preset, target.upstream.base_url)

    quota_until: dict[tuple[int, str], float] = {}  # (upstream, model) -> monotonic time its quota may be back

    def block_quota(upstream_id: int, model: str, wait: float | None) -> None:
        """A provider said a quota is used up: skip that upstream for this model for a while
        (its suggested wait, else an hour; daily quotas come back the next day)."""
        quota_until[(upstream_id, model)] = time.monotonic() + min(max(wait or QUOTA_BLOCK_S, 30), 6 * 3600)

    def quota_blocked(upstream_id: int, model: str) -> bool:
        until = quota_until.get((upstream_id, model))
        if until is None:
            return False
        if until <= time.monotonic():
            quota_until.pop((upstream_id, model), None)
            return False
        return True

    limiter = RateLimiter()
    runs = Runs()

    def policy_of(client: str) -> ClientPolicy:
        for key in snapshot.clients.values():
            if key.name == client:
                return key.policy
        return ClientPolicy()

    def eligible(ticket) -> bool:
        """Client-level gates checked whenever a slot could be handed out."""
        policy = policy_of(ticket.client)
        if policy.max_active is not None and queue.client_active(ticket.client) >= policy.max_active:
            return False
        # on_limit=delay: wait in the queue (a retry or failover of a request already counted doesn't wait again)
        if not ticket.requeued and limiter.wait_s(ticket.client, policy) > 0:
            alerts.client_limited(ticket.client, rejected=False)
            return False
        return True

    affinity: dict[str, tuple[int, float]] = {}  # session -> (upstream id, last used, monotonic)

    def on_grant(ticket) -> None:
        ticket.trial = circuits.begin(ticket.target.upstream_id)
        if not ticket.requeued:  # a retry or failover is the same request: counted once for rate limits
            limiter.record_request(ticket.client)
        if ticket.session is not None:
            affinity[ticket.session] = (ticket.target.upstream_id, time.monotonic())
            if len(affinity) > 20_000:  # bound memory: drop the stalest half
                for session, _ in sorted(affinity.items(), key=lambda kv: kv[1][1])[:10_000]:
                    affinity.pop(session, None)

    def sticky_upstream(session: str | None) -> int | None:
        if not session or not cfg().sticky_routing:
            return None
        entry = affinity.get(session)
        if entry is None or time.monotonic() - entry[1] > cfg().affinity_ttl_s:
            return None
        return entry[0]

    queue = SlotQueue(available=available, on_grant=on_grant, eligible=eligible)

    def cfg() -> Settings:
        return snapshot.settings

    def keepalive_s() -> float:
        """The keep-alive interval, never so small that waiting turns into a busy loop."""
        return max(0.1, cfg().keepalive_interval_s)

    upstream_identity: dict[int, tuple[str, str]] = {}  # upstream id -> (base URL, key) its model list came from

    def apply_snapshot() -> None:
        s = snapshot.settings
        queue.set_scheduling(s.aging_s, s.session_window_s, s.session_aware, s.fair_share, s.lb_strategy)
        queue.paused = snapshot.mode == "paused"
        if snapshot.mode == "maintenance":
            queue.evict_waiters()
        pools = {p.id: (p.max_concurrency, p.min_spacing_ms) for p in snapshot.pools.values()}
        # /v1/embeddings on a pool with its own limit use a second set of slots (pool id negated)
        pools.update({-p.id: (p.embedding_concurrency, 0) for p in snapshot.pools.values() if p.embedding_concurrency})
        queue.set_pools(pools)
        circuits.threshold, circuits.cooldown_s = s.circuit_threshold, s.circuit_cooldown_s
        guard.limit, guard.block_s = s.auth_fail_limit, s.auth_block_s
        # an upstream whose address or key changed may be another provider or plan: its model list is fetched again
        now_is = {t.id: (t.upstream.base_url, t.api_key) for t in snapshot.upstreams.values()}
        moved = {i for i, was in upstream_identity.items() if i in now_is and now_is[i] != was}
        upstream_identity.clear()
        upstream_identity.update(now_is)
        catalogs.forget(set(snapshot.upstreams) - moved)
        catalogs.filters = {
            t.id: rule for t in snapshot.upstreams.values() if (rule := parse_filter(t.upstream.model_filter))
        }
        catalogs.extras = {
            t.id: tuple(m.strip() for m in t.upstream.extra_models.split(",") if m.strip())
            for t in snapshot.upstreams.values()
            if t.upstream.extra_models
        }

    def reload() -> None:
        """Re-read configuration from the database and apply it live."""
        nonlocal snapshot
        snapshot = load_snapshot(store)
        context_sizes.load(store.list_model_limits())
        overrides = store.list_model_prices()  # a price set on the Models page: the next answer's cost uses it
        price_overrides.clear()
        price_overrides.update(overrides)
        apply_snapshot()
        edit_engine.forget()  # what prompt edits read and kept: from the database again
        log.info(json.dumps({"event": "config_reloaded", **summary()}))

    edit_engine = edits_mod.Engine(
        edits_mod.EditStore(
            seen=store.edit_seen,
            add_made=store.add_made_edits,
            result=store.edit_result,
            keep_result=store.keep_edit_result,
            reload=reload,
            set_seen=store.set_made_seen,
        )
    )
    rule_hits: dict[int, tuple[int, float]] = {}  # answer rule id -> (answers it decided, when last), till written
    tag_hits: dict[int, tuple[int, float]] = {}  # tag id -> (answers it was given to, when last), till written
    rule_outcomes: list[tuple[int, bool]] = []  # (rule id, the checker agreed?), till written (app/answer_rules.py)
    answer_samples: list[tuple[int, str, str, str]] = []  # checked answers kept for rule makers, till written
    learning_clients: dict[int, ClientKey] = {}  # alias id -> the client its rule maker asks as (its last checked)
    makers_running: set[int] = set()  # aliases whose rule maker is at work
    spots_running: dict[int | None, int] = {}  # alias id -> its spot checks in flight
    background_tasks: set[asyncio.Task] = set()  # spot checks and rule makers in flight

    def summary() -> dict:
        s = snapshot.settings
        return {
            "upstreams": {t.upstream.name: t.pool.name for t in snapshot.upstreams.values() if t.usable},
            "pools": {p.name: p.max_concurrency for p in snapshot.pools.values()},
            "clients": {c.name: c.priority for c in snapshot.clients.values()} or "none",
            "scheduling": {
                "aging_s": s.aging_s,
                "session_aware": s.session_aware,
                "fair_share": s.fair_share,
                "lb_strategy": s.lb_strategy,
            },
        }

    def on_circuit_change(upstream_id: int, state: str, reason: str) -> None:
        target = snapshot.upstreams.get(upstream_id)
        name = target.upstream.name if target else upstream_id
        log.warning(json.dumps({"event": "circuit", "upstream": name, "state": state, "reason": reason}))
        alerts.circuit(str(name), state, reason)
        if state == "closed":
            queue.poke()

    circuits.on_change = on_circuit_change
    apply_snapshot()

    async def refresh_catalog(target: Target) -> bool:
        return await catalogs.refresh(
            app.state.client, target.id, target.upstream.base_url, target.api_key, target.upstream.name
        )

    pending_usage: list[dict] = []
    inflight: dict[str, RequestLog] = {}  # request id -> its log, while queued or running
    usage_version = [0]  # bumped whenever usage rows are written (the Usage page refreshes)

    price_overrides: dict = {}

    def listed_price(model: str, target: Target, entry: dict | None, overrides: dict) -> Price | None:
        """What one request to ``model`` costs on ``target``: yours when set; else nothing extra on a monthly plan,
        the upstream's own price where its model list states one (OpenRouter), else QueueRouter's price for the name."""
        found = functools.partial(resolve, model, overrides, prices, target.id)
        name = snapshot.names.name(model, target.upstream.name)
        if (target.id, model) in overrides or (EVERY, model) in overrides:
            return found(name)
        if target.pool.monthly_price:
            return Price(0.0, 0.0, 0.0, source="plan")
        listed = (entry or {}).get("pricing")
        if isinstance(listed, dict):
            try:
                if "input_per_m" in listed:  # Refuseless: USD per million tokens, your discounts applied
                    rates = [float(listed.get(k) or listed.get("input_per_m") or 0) * 1e-6 for k in PER_M_PRICES]
                else:  # OpenRouter: USD per token, as strings
                    rates = [
                        float(listed.get(k) or listed.get("prompt") or 0)
                        for k in ("prompt", "completion", "input_cache_read")
                    ]
            except (TypeError, ValueError):
                rates = []
            if len(rates) == 3 and min(rates) >= 0:  # -1: priced per request (routers)
                return Price(*(r * 1e6 for r in rates), source="upstream")
        return found(name)

    def price_on(model: str, target: Target, entry: dict | None, overrides: dict) -> Price | None:
        price = listed_price(model, target, entry, overrides)
        return dataclasses.replace(price, writes_cache=True) if price and claude.native(target.upstream) else price

    def model_price(model: str, pairs: list, overrides: dict) -> Price | None:
        """The price opencode is told: the highest across the upstreams that may serve it (so it never shows less
        than a request may cost)."""
        known = [p for p in (price_on(model, t, e, overrides) for t, e in pairs) if p is not None]
        return max(known, key=lambda p: (p.input + p.output, p.output)) if known else None

    def cost_of(
        model: str, prompt: int, completion: int, cached: int, upstream: str | None = None, written: int = 0
    ) -> float:
        model = unfast(model)[0] or ""  # fast usage (fast:<model>) costs what the model does
        upstream_id, name = snapshot.names.id_of(upstream), snapshot.names.name(model, upstream)
        price = resolve(model, price_overrides, prices, upstream_id, name)
        costs = token_cost(price, prompt, completion, cached, written)
        return sum(costs) if costs else 0.0

    def answer_cost(rlog: RequestLog, target: Target) -> costs_mod.CostOf:
        """What an answer's tokens cost, for its ``usage.cost``: at the price apps are told for the model that
        answered on the upstream that served it (price_on), so the figure is the one an app works out from the
        prices in the model list. Nothing extra on a monthly plan; None for a model without a price."""
        model = unfast(rlog.fields["target_model"] or rlog.fields["model"] or "")[0] or ""
        model = snapshot.names.unpin(model)[0]
        entry = next((m for m in catalogs.models(target.id, raw=True) if m["id"] == model), None)
        price = price_on(model, target, entry, price_overrides)
        return functools.partial(costs_mod.request_cost, price)

    mix_read: dict = {"at": None, "since": "", "mix": DEFAULT_MIX}

    def mix_due() -> bool:
        """Read once a day, so names change rarely, and again when the day it counts from changes."""
        at = mix_read["at"]
        return at is None or mix_read["since"] != cfg().price_mix_since or time.monotonic() - at > MIX_REFRESH_S

    def read_mix() -> tuple[float, float, float]:
        since = cfg().price_mix_since
        mix_read.update(at=time.monotonic(), since=since, mix=token_mix(*store.token_totals(MIX_DAYS, since)))
        return mix_read["mix"]

    async def current_mix() -> tuple[float, float, float]:
        """The token mix of the last days (from the day set on the Models page, when later), for the prices in
        opencode names."""
        return await asyncio.to_thread(read_mix) if mix_due() else mix_read["mix"]

    monthly = MonthlyUsage(cost_of)

    async def refresh_quotas() -> None:
        """Re-read this month's usage (and prices); alert clients close to a monthly quota."""
        overrides = await asyncio.to_thread(store.list_model_prices)
        price_overrides.clear()  # swapped at once: requests finishing meanwhile keep the manual prices
        price_overrides.update(overrides)
        month = month_of(time.time())
        monthly.refresh(await asyncio.to_thread(store.usage_month, month))
        for entry in pending_usage:  # finished but not written yet: not in those rows, so counted again here
            monthly.observe(entry)
        for key in snapshot.clients.values():
            share = quota_share(key.policy, monthly.used(key.name))
            if share is not None:
                alerts.quota(key.name, share, month)

    exporter = tracing.Exporter()

    def sink(entry: dict) -> None:
        pending_usage.append(entry)
        inflight.pop(entry.get("id"), None)
        alerts.observe(entry)
        if entry.get("trace"):
            exporter.observe(entry)
        monthly.observe(entry)

    stats.sink = sink
    pending_content: list[tuple[str, float, str, bytes, bytes, dict | None]] = []

    def content_sink(rid: str, client: str, req: bytes, resp: bytes, detail: dict | None = None) -> None:
        pending_content.append((rid, time.time(), client, req, resp, detail))

    stats.content_sink = content_sink

    async def flush_usage() -> None:
        """Write finished requests (and logged content) to the database off the event loop."""
        if pending_usage:
            rows = pending_usage[:]
            pending_usage.clear()
            try:
                await asyncio.to_thread(store.record_requests, rows, cfg().request_log_days > 0)
                usage_version[0] += 1
            except Exception as exc:  # never let logging break serving
                log.error(json.dumps({"event": "usage_write_failed", "error": repr(exc)[:200], "rows": len(rows)}))
        if pending_content:
            limit = cfg().content_log_max_kb * 1024
            contents = []
            taken = pending_content[:]
            pending_content.clear()  # first: one entry that can't be read must not block the rest for good
            for rid, ts, client, req, resp, detail in taken:
                try:
                    reply = content_log.readable_reply(resp)
                except Exception:  # an answer in a shape we don't know: kept as it came
                    reply = resp.decode("utf-8", "replace")
                request_text, cut_req = content_log.clip(req.decode("utf-8", "replace"), limit)
                reply_text, cut_resp = content_log.clip(reply, limit)
                edited = json.dumps(content_log.clip_edits(detail, limit), ensure_ascii=False) if detail else None
                contents.append((rid, ts, client, request_text, reply_text, cut_req or cut_resp, edited))
            try:
                await asyncio.to_thread(store.save_contents, contents)
            except Exception as exc:
                log.error(json.dumps({"event": "content_write_failed", "error": repr(exc)[:200]}))
        if hits := edit_engine.take_hits():  # how often each prompt edit changed something (Edits page)
            try:
                await asyncio.to_thread(store.add_edit_hits, hits)
            except Exception as exc:
                log.error(json.dumps({"event": "edit_hits_write_failed", "error": repr(exc)[:200]}))
        if rule_hits:  # how often each answer rule decided an answer (Rules page)
            taken = dict(rule_hits)
            rule_hits.clear()
            try:
                await asyncio.to_thread(store.add_rule_hits, taken)
            except Exception as exc:
                log.error(json.dumps({"event": "rule_hits_write_failed", "error": repr(exc)[:200]}))
        if tag_hits:  # how often each tag was given (Taggers page)
            taken = dict(tag_hits)
            tag_hits.clear()
            try:
                await asyncio.to_thread(store.add_tag_hits, taken)
            except Exception as exc:
                log.error(json.dumps({"event": "tag_hits_write_failed", "error": repr(exc)[:200]}))
        if rule_outcomes:  # the checker agreeing with rules, or not: some turn on or go back to watching by themselves
            outcomes = rule_outcomes[:]
            rule_outcomes.clear()
            try:
                if changed := await asyncio.to_thread(store.apply_rule_outcomes, outcomes):
                    for note in changed:
                        log.info(json.dumps({"event": "rule_state_changed", "note": note}))
                    reload()
            except Exception as exc:
                log.error(json.dumps({"event": "rule_outcomes_write_failed", "error": repr(exc)[:200]}))
        learners = {a.id for a in snapshot.aliases.values() if a.learn_rules != "off"}
        for alias_id in set(learning_clients) - learners:  # deleted, or its rule maker turned off
            learning_clients.pop(alias_id, None)
        if answer_samples:  # checked answers kept for rule makers, which may now have enough to propose rules
            samples = [s for s in answer_samples if s[0] in learners]
            answer_samples.clear()
            try:
                keep, days = rule_maker_mod.SAMPLE_KEEP, rule_maker_mod.SAMPLE_DAYS
                await asyncio.to_thread(store.add_samples, samples, keep, days)
                learning = await asyncio.to_thread(store.rule_learning)
            except Exception as exc:
                log.error(json.dumps({"event": "samples_write_failed", "error": repr(exc)[:200]}))
            else:
                for alias_id in {s[0] for s in samples}:
                    if rule_maker_mod.due(learning.get(alias_id) or {}, time.time()):
                        start_rule_maker(alias_id)

    def start_rule_maker(alias_id: int) -> str:
        """An alias's rule maker reads its kept answers and proposes rules, in the background; "" once it's
        started, else why not."""
        alias = next((a for a in snapshot.aliases.values() if a.id == alias_id), None)
        if alias is None or alias.learn_rules == "off":
            return "its rule maker is off"
        if alias_id in makers_running:
            return "it's already at work"
        client = learning_clients.get(alias_id)
        if client is None:  # it asks as the client whose answers it learns from: one since this start
            return "it starts after the alias's next checked answer"
        makers_running.add(alias_id)
        in_background(make_rules(alias, client))
        return ""

    async def make_rules(alias, client: ClientKey) -> None:
        """One run of an alias's rule maker (app/rule_maker.py): its model reads the kept answers and proposes
        rules; those that would have decided the kept answers rightly are added (watching, or on, or waiting for
        you, by the alias's settings) at the end of its rules. Its run is noted whatever happens, so a run that
        fails isn't tried again at once."""
        note = "it failed"
        try:
            samples = await asyncio.to_thread(store.samples_for, alias.id)
            rules = [snapshot.rules[i] for i in alias.answer_rules if i in snapshot.rules]
            avoid = [answer_rules.rule_key(r.kind, r.find, r.negate) for r in rules]
            avoid += await asyncio.to_thread(store.made_rule_keys, alias.id)
            first = snapshot.taggers.get(alias.tag_chain[0].tagger) if alias.tag_chain else None
            model = alias.learn_model or (first.model if first else "") or alias.target_model
            how = taggers_mod.describe(alias.tag_chain, snapshot.taggers, snapshot.tags)
            payload = rule_maker_mod.payload(model, how, rules, samples)
            with made_for(alias.name):
                body = await internal_completion(client, payload, "low", tag="check", role="rule maker")
            answer = edits_mod.reply_text(body) if body is not None else None
            proposals = rule_maker_mod.parse(answer) if answer else None
            if proposals is None:
                note = "its model's answer wasn't the rules asked for" if answer else "its model's request failed"
            else:  # its patterns are tried off the event loop: a slow one can't hold up serving
                made, dropped = await asyncio.to_thread(
                    rule_maker_mod.keep, proposals, samples, avoid, alias.learn_rules
                )
                names = await asyncio.to_thread(store.add_made_rules, alias.id, made)
                note = rule_maker_mod.summary(names, made, dropped, len(proposals))
                if names:
                    reload()
        except Exception as exc:
            note = f"it failed: {type(exc).__name__}"
            log.error(json.dumps({"event": "rule_maker_failed", "alias": alias.name, "error": repr(exc)[:200]}))
        finally:
            makers_running.discard(alias.id)
            with contextlib.suppress(Exception):
                await asyncio.to_thread(store.note_rule_maker_run, alias.id, note)
            log.info(json.dumps({"event": "rule_maker_ran", "alias": alias.name, "note": note}))

    def restore_rate_windows() -> None:
        """After a restart, rebuild the last 24 h of rate-limit windows from the request log."""
        requests: dict[str, list[float]] = {}
        tokens: dict[str, list[tuple[float, int]]] = {}
        for row in store.recent_activity(time.time() - 86_400):
            started = row["ts"]  # close enough: rows are written when requests finish
            requests.setdefault(row["client"], []).append(started)
            used = (row["prompt_tokens"] or 0) + (row["completion_tokens"] or 0)
            if used:
                tokens.setdefault(row["client"], []).append((started, used))
        for client in requests:
            limiter.seed(client, requests[client], tokens.get(client, []))

    price_attempt = [0.0]  # last catalog download attempt (at most hourly when failing)
    score_attempt = [0.0]  # the same for the strength index
    reference_attempt = [0.0]  # and for the reference model list
    voice_attempt = [0.0]  # and for the voices of Qwen's speech models
    history: collections.deque[tuple[float, int, int]] = collections.deque(maxlen=HISTORY_POINTS)

    async def background() -> None:
        """Wake waiters when circuit cooldowns end; write usage; probe broken upstreams; refresh
        model lists; prune old request rows."""
        last_health = 0.0
        last_prune = 0.0
        last_sample = 0.0
        last_quota = 0.0
        last_trace = 0.0
        peak = [0, 0]  # active, queued since the last sample
        while True:
            await asyncio.sleep(1)
            peak[0], peak[1] = max(peak[0], queue.active), max(peak[1], queue.queued)
            if time.monotonic() - last_sample >= HISTORY_EVERY_S:  # chart: the peak of each interval
                last_sample = time.monotonic()
                history.append((round(time.time()), peak[0], peak[1]))
                peak[0] = peak[1] = 0
            if queue.queued:
                queue.poke()
            try:
                await flush_usage()
            except Exception as exc:  # e.g. the disk is full: keep the loop (and the queue) going
                log.error(json.dumps({"event": "usage_flush_failed", "error": repr(exc)[:200]}))
            if snapshot.mode == "running":
                try:
                    await job_runner.tick(cfg().max_jobs_in_flight, max(0, queue.queued - len(job_runner.running)))
                except Exception as exc:  # jobs must never stop the loop
                    log.error(json.dumps({"event": "job_tick_failed", "error": repr(exc)[:200]}))
            try:
                alerts.check(queue.queued, queue.oldest_wait_s())
                await alerts.check_slow()
            except Exception as exc:  # alerts must never stop the loop
                log.error(json.dumps({"event": "alert_check_failed", "error": repr(exc)[:200]}))
            if exporter.pending and (time.monotonic() - last_trace > 5 or len(exporter.pending) >= tracing.BATCH):
                last_trace = time.monotonic()
                s = cfg()
                if s.otel_endpoint:
                    asyncio.ensure_future(
                        exporter.flush(
                            app.state.client, s.otel_endpoint, s.otel_headers, s.otel_service_name, __version__
                        )
                    )
                else:
                    exporter.pending.clear()
            if time.monotonic() - last_quota > 60:
                last_quota = time.monotonic()
                try:
                    await refresh_quotas()
                except Exception as exc:
                    log.error(json.dumps({"event": "quota_refresh_failed", "error": repr(exc)[:200]}))
            if cfg().price_catalog_enabled and prices.stale and time.time() - price_attempt[0] > 3600:
                price_attempt[0] = time.time()
                asyncio.ensure_future(prices.refresh(app.state.client))  # don't hold up the loop
            if reference.stale and time.time() - reference_attempt[0] > 3600:
                reference_attempt[0] = time.time()
                asyncio.ensure_future(reference.refresh(app.state.client))
            if voices.stale(cfg().voices_refresh_days) and time.time() - voice_attempt[0] > 3600:
                voice_attempt[0] = time.time()
                if any(media_mod.qwen(t.upstream) for t in snapshot.upstreams.values()):  # only where they're used
                    asyncio.ensure_future(voices.refresh(app.state.client))
            if cfg().rank_key and scores.stale and time.time() - score_attempt[0] > 3600:
                score_attempt[0] = time.time()
                asyncio.ensure_future(scores.refresh(app.state.client, cfg().rank_key))
            if time.monotonic() - last_prune > 3600:
                last_prune = time.monotonic()
                try:
                    if cfg().request_log_days > 0:
                        await asyncio.to_thread(store.prune_requests, cfg().request_log_days)
                    await asyncio.to_thread(store.prune_notifications)
                    await asyncio.to_thread(store.prune_responses, responses_api.STORE_DAYS)
                    await asyncio.to_thread(prune_media)
                    await asyncio.to_thread(store.prune_jobs, cfg().job_retention_days)
                    await asyncio.to_thread(store.prune_content, cfg().content_log_days)
                    await asyncio.to_thread(store.prune_summaries, cfg().compaction_keep_days)
                    await asyncio.to_thread(store.prune_edit_results, EDIT_RESULT_DAYS)
                    await asyncio.to_thread(store.prune_samples, rule_maker_mod.SAMPLE_DAYS)
                except Exception as exc:  # e.g. database locked or disk full: try again next hour
                    log.error(json.dumps({"event": "prune_failed", "error": repr(exc)[:200]}))
                try:
                    await asyncio.to_thread(auto_backup, store, bootstrap.data_dir, cfg().backup_keep_days)
                except Exception as exc:  # e.g. disk full: say so, keep serving
                    log.error(json.dumps({"event": "auto_backup_failed", "error": repr(exc)[:200]}))
                    alerts.fire("backup_failed", "", "Automatic backup failed", repr(exc)[:300])
            if time.monotonic() - last_health < HEALTH_INTERVAL_S:
                continue
            last_health = time.monotonic()
            for target in list(snapshot.upstreams.values()):
                if not target.usable or target.id in health_checks:
                    continue
                state = circuits.state(target.id)
                # an upstream whose model list was never fetched (a Claude account) would fail this probe every
                # time and stay out: its trial is the next request instead
                probing = state == "half-open" and circuits.allows(target.id) and not catalogs.failed(target.id)
                if probing:
                    circuits.begin(target.id)
                elif not (state == "closed" and catalogs.stale(target.id, CATALOG_MAX_AGE_S)):
                    continue
                health_checks[target.id] = asyncio.ensure_future(health_check(target, probing))

    health_checks: dict[int, asyncio.Future] = {}  # upstream id -> its probe or model-list refresh, while it runs

    async def health_check(target: Target, probing: bool) -> None:
        """A half-open upstream's probe, or a model-list refresh: beside the background loop, not in it (an
        unreachable upstream can take its whole connect timeout, and the loop wakes the queue every second)."""
        try:
            ok = await refresh_catalog(target)
            if probing and ok:
                circuits.success(target.id)
            elif probing:
                circuits.failure(target.id, "health probe failed")
        except Exception as exc:  # e.g. an unusable address: a failed probe, not a stopped loop
            if probing:
                circuits.failure(target.id, f"health probe failed: {type(exc).__name__}")
            log.error(json.dumps({"event": "health_probe_failed", "upstream": target.id, "error": repr(exc)[:200]}))
        finally:
            health_checks.pop(target.id, None)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        watch_stop_signals(app)
        app.state.client = httpx.AsyncClient(
            transport=transport, limits=httpx.Limits(max_connections=200, max_keepalive_connections=40)
        )
        log.info(json.dumps({"event": "startup", "version": __version__, **summary()}))
        if not snapshot.configured:
            log.warning(json.dumps({"event": "no_upstream", "message": "add an upstream in the admin UI"}))
        if not bootstrap.public_url:
            log.warning(
                json.dumps(
                    {
                        "event": "public_url_unset",
                        "message": "set PUBLIC_URL: without it, links in the opencode config and plugin come from "
                        "the request's Host header",
                    }
                )
            )
        for target in snapshot.upstreams.values():
            if target.usable:
                asyncio.ensure_future(refresh_catalog(target))
        restore_rate_windows()
        with contextlib.suppress(Exception):  # quotas are read again every minute anyway
            await refresh_quotas()
        alerts.started(__version__)
        if requeued := job_runner.start():
            log.info(json.dumps({"event": "jobs_resumed", "jobs": requeued}))
        task = asyncio.ensure_future(background())
        idle_task = asyncio.ensure_future(idle_updates())
        yield
        task.cancel()
        idle_task.cancel()
        for check in list(health_checks.values()):
            check.cancel()
        await job_runner.stop()
        await edit_engine.close()
        await flush_usage()
        if exporter.pending and cfg().otel_endpoint:
            with contextlib.suppress(Exception):
                s = cfg()
                await asyncio.wait_for(
                    exporter.flush(app.state.client, s.otel_endpoint, s.otel_headers, s.otel_service_name, __version__),
                    10,
                )
        with contextlib.suppress(Exception):
            await asyncio.wait_for(alerts.drain(), 15)
        await app.state.client.aclose()
        store.close()

    app = FastAPI(
        title="QueueRouter", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None
    )
    app.state.store = store
    app.state.reload = reload
    app.state.bootstrap = bootstrap
    app.state.stats = stats
    app.state.edit_engine = edit_engine
    app.state.start_rule_maker = start_rule_maker  # the Rules page's "Propose rules now"
    app.state.makers_running = makers_running
    app.state.circuits = circuits
    app.state.prices = prices
    app.state.scores = scores
    app.state.reference = reference  # OpenRouter's list: thinking levels by name (tests set it)
    app.state.voices = voices  # the voices of Qwen's speech models (tests set and refresh them)
    app.state.alerts = alerts
    app.state.restart = lambda: os.kill(os.getpid(), signal.SIGTERM)  # Docker's restart policy starts us again

    # -- helpers ---------------------------------------------------------------------------

    def authenticate(request: Request, key: str | None = None) -> tuple[ClientKey | None, JSONResponse | None]:
        """The calling client, or an error response to return instead. ``key``: one given another way than in the
        request's headers (in the address: /mcp/media/<key>)."""
        ip = client_ip(request, bootstrap.trusted_proxies)
        user_agent = request.headers.get("user-agent", "")
        if remaining := guard.is_blocked(ip):
            guard.refused(ip, user_agent)
            retry_after = {"Retry-After": str(int(remaining) + 1)}
            return None, error_response("too many failed authentication attempts", 429, "auth_blocked", **retry_after)
        key = key or presented_key(request)
        client = find_client(key, snapshot.clients, cfg().allow_no_auth, snapshot.any_clients)
        if client is None:
            key_refused(request, ip, key, guard.fail(ip, user_agent))
            return None, error_response("invalid or missing API key", 401, "invalid_api_key")
        if not client.policy.allows_app(user_agent):
            # Recorded with the User-Agent that was used; the caller isn't told which one is expected.
            rlog = RequestLog(f"qr-{uuid.uuid4().hex[:12]}", request.method, request.url.path, ip)
            rlog.fields.update(
                client=client.name,
                user_agent=user_agent[:300] or None,
                client_headers=client_identity(request.headers, None),
            )
            rlog.finish(stats, outcome="refused", status=403, error="app not allowed for this key (see User-Agent)")
            return None, error_response("this key can't be used from this app", 403, "app_not_allowed")
        return client, None

    def key_refused(request: Request, ip: str, key: str | None, blocked: bool) -> None:
        """A key that didn't get in, on the Requests page with the app and why (never the key itself): a key
        replaced by New key that some app still sends shows which app. The caller is told only 401."""
        hashed = hash_key(key) if key else ""
        if not key:
            reason = "no key (Authorization: Bearer, or x-api-key)"
        elif inactive := snapshot.inactive_clients.get(hashed):
            reason = f"the key of {inactive[0]}, which is {inactive[1]}"
        elif known := snapshot.clients.get(hashed):
            reason = f"the key of {known.name}, which is expired"  # since the configuration was loaded
        else:
            reason = "unknown key: mistyped, or replaced by New key"
        if blocked:
            reason += f"; {guard.limit} in a minute from this address: it's blocked for {how_long(guard.block_s)}"
        rlog = RequestLog(f"qr-{uuid.uuid4().hex[:12]}", request.method, request.url.path, ip)
        rlog.fields.update(
            user_agent=request.headers.get("user-agent", "")[:300] or None,
            client_headers=client_identity(request.headers, None),
        )
        rlog.finish(stats, outcome="refused", status=401, error=reason)

    def not_configured() -> JSONResponse | None:
        if not snapshot.configured:
            return error_response("no upstream configured yet: add one in the admin UI", 503, "not_configured")
        return None

    def mode_refusal() -> JSONResponse | None:
        """Draining and maintenance refuse new requests; paused still accepts (and queues)."""
        if snapshot.mode in ("draining", "maintenance"):
            message = snapshot.maintenance_message or f"QueueRouter is {snapshot.mode}; try again later"
            retry = "30" if snapshot.mode == "draining" else "300"  # draining ends with a restart, soon
            return error_response(message, 503, snapshot.mode, **{"Retry-After": retry})
        return None

    def model_allowed(allowed: Collection[str], real: str, upstream: str, public: str) -> bool:
        """Whether a group's list (empty = every model) lets in ``real`` on ``upstream``: by its ID for apps, the real
        ID with its provider, or the real ID alone unless an alias has that name (a bare name is the alias's, as in
        requests: the model then needs its provider). A model doesn't bring the aliases that send to it."""
        if not allowed or public in allowed or f"{real}@{upstream}" in allowed:
            return True
        if app_ids().bare.get((upstream, real)) in allowed:  # its ID before the provider was in every ID
            return True
        return real in allowed and real not in snapshot.aliases

    def policy_refusal(client: ClientKey, model: str | None, allowed_by: set[str | None]) -> JSONResponse | None:
        """Admission checks from the client's policy (the only place QueueRouter itself says no).
        ``allowed_by``: the entries of the group's list that let the request in (see serve)."""
        policy = client.policy
        if policy.allowed_models and not allowed_by & set(policy.allowed_models):
            return error_response(f"model '{model}' is not allowed for this key", 403, "model_not_allowed")
        if policy.max_queued is not None and queue.client_queued(client.name) >= policy.max_queued:
            return error_response(
                "too many queued requests for this key", 429, "client_queue_full", **{"Retry-After": "5"}
            )
        if reason := over_quota(policy, monthly.used(client.name)):
            return error_response(
                f"{reason}; it resets at the start of next month (UTC)",
                429,
                "monthly_quota_exceeded",
                **{"Retry-After": str(seconds_to_next_month(time.time()))},
            )
        if policy.on_limit == "reject" and (wait := limiter.wait_s(client.name, policy)) > 0:
            alerts.client_limited(client.name, rejected=True)
            return error_response(
                "rate limit reached for this key", 429, "rate_limited", **{"Retry-After": str(math.ceil(wait))}
            )
        return None

    def model_context(model: str | None, candidates: tuple[Candidate, ...]) -> int | None:
        """Context the request can count on: the smallest across the upstreams it may go to
        (model's own limit, capped by each pool's plan). None when unknown."""
        contexts = []
        for candidate in candidates:
            target = snapshot.upstreams.get(candidate.upstream_id)
            if target is None:
                continue
            entry = next((m for m in catalogs.models(target.id, raw=True) if m["id"] == model), None)
            known = model_limits(sized(model or "", target, entry), [target.pool.context_cap])
            if known is None:
                return None  # one candidate with unknown context: don't guess
            contexts.append(known["context"])
        return min(contexts) if contexts else None

    def model_output(model: str | None, candidates: tuple[Candidate, ...]) -> int | None:
        """The longest answer the model gives, when it's known for every upstream it may go to (see sized): the
        smallest of them. None when one isn't known."""
        sizes = []
        for candidate in candidates:
            target = snapshot.upstreams.get(candidate.upstream_id)
            if target is None:
                continue
            entry = next((m for m in catalogs.models(target.id, raw=True) if m["id"] == model), None)
            size = listed_output(sized(model or "", target, entry))
            if size is None:
                return None
            sizes.append(size)
        return min(sizes) if sizes else None

    def output_source(model: str, target: Target, entry: dict | None) -> tuple[int | None, str]:
        """The longest answer ``model`` gives on ``target`` and where that comes from, first known first: yours (the
        Models page), learned from the provider refusing a bigger one, its model list, models.dev."""
        key = (target.id, model)
        manual = context_sizes.manual_for(model, target.id)
        if manual and manual.output:
            return manual.output, "yours"
        if key in context_sizes.learned_output:
            return context_sizes.learned_output[key], "learned"
        if (listed := listed_output(entry)) is not None:
            return listed, "its list"
        provider = prices.provider_of(target.upstream.base_url)  # the catalog the prices come from
        if found := prices.output(model, provider, snapshot.names.custom.get(key)):
            return found[0], f"models.dev: {found[1]}"
        return None, ""

    def context_source(model: str, target: Target, entry: dict | None) -> tuple[int | None, str]:
        """The context ``model`` has on ``target`` and where that comes from, first known first: yours (the Models
        page), learned from the provider's "too long" error, its model list, models.dev (Qwen Cloud's list states
        none)."""
        key = (target.id, model)
        manual = context_sizes.manual_for(model, target.id)
        if manual and manual.context:
            return manual.context, "yours"
        if key in context_sizes.learned:
            return context_sizes.learned[key], "learned"
        if (listed := model_limits(entry, ())) is not None:
            return listed["context"], "its list"
        provider = prices.provider_of(target.upstream.base_url)
        if found := prices.context(model, provider, snapshot.names.custom.get(key)):
            return found[0], f"models.dev: {found[1]}"
        return None, ""

    def sized(model: str, target: Target, entry: dict | None) -> dict | None:
        """``entry`` (a model list item, None when not listed) with the sizes QueueRouter knows beyond it: yours and
        the learned ones (context_sizes), else models.dev's context (context_source), and the output size in use as
        ``max_output_tokens`` (output_source). Its context is in ``context_length`` too, whatever field its provider
        used (lutheos: ``context_window`` only): some apps read nothing else (oh-my-pi, which then takes 128k)."""
        merged = context_sizes.apply(model, target.id, entry)
        if model_limits(merged, ()) is None:
            context, _ = context_source(model, target, entry)
            if context is not None:
                merged = {**(merged or {"id": model}), "context_length": context}
        output, _ = output_source(model, target, entry)
        if output is not None and (merged or {}).get("max_output_tokens") != output:  # the key every reader knows
            merged = {**(merged or {"id": model}), "max_output_tokens": output}
        if merged and "context_length" not in merged and (known := model_limits(merged, ())) is not None:
            merged = {**merged, "context_length": known["context"]}
        return merged

    def candidates_for(model: str | None, only: tuple[int, ...] = (), raw: bool = False) -> tuple[Candidate, ...]:
        """Usable upstreams for ``model``: those that list it, or all of them if none does
        (the upstream then decides; lists may be stale or incomplete), plus those whose list isn't fetched
        yet (just added). One whose list can't be fetched only gets models no list names: a Claude account
        must not get "hf:..." models another upstream lists, nor ones hidden there. ``only`` restricts the
        choice (an alias pinned to some upstreams). A model hidden on an upstream (Upstreams page) isn't
        sent there, except with ``raw``: an alias, summary model or council member names it."""
        usable = [t for t in snapshot.upstreams.values() if t.usable and (not only or t.id in only)]
        if model:
            listing = [t for t in usable if (ids := catalogs.ids(t.id, raw)) is not None and model in ids]
            pending = [  # its choice of models is known before its list is: a model hidden there stays hidden
                t
                for t in usable
                if catalogs.ids(t.id) is None and not catalogs.failed(t.id) and (raw or catalogs.offered(t.id, model))
            ]
            if listing:
                usable = listing + pending
            else:
                if any(model in (catalogs.ids(t.id, raw=True) or ()) for t in usable):  # listed, but hidden
                    usable = [t for t in usable if not catalogs.failed(t.id)]
                if not raw:
                    usable = [t for t in usable if catalogs.offered(t.id, model)]
        order = {uid: i for i, uid in enumerate(snapshot.upstreams)}
        return tuple(Candidate(t.id, t.pool.id, t.upstream.weight, order[t.id]) for t in usable)

    def split_pin(name: str | None) -> tuple[str | None, tuple[int, ...]]:
        """ "model@upstream" -> ("model", (that upstream's id,)): only that upstream serves it. Split only when
        the part after the last "@" is exactly an upstream's name, so model ids containing "@" still work."""
        if not name or "@" not in name:
            return name, ()
        bare, _, upstream = name.rpartition("@")
        target = next((t for t in snapshot.upstreams.values() if t.upstream.name == upstream), None)
        return (bare, (target.id,)) if target is not None and bare else (name, ())

    def first_model(name: str | None) -> tuple[str | None, tuple[int, ...]]:
        """The model a name sends to first and the upstreams it may go to (none = any): an alias's model, through
        the aliases it forwards to, else the name itself; ``model@upstream`` only there. None: a loop."""
        only: tuple[int, ...] = ()
        seen: set[str] = set()
        while name and (alias := snapshot.aliases.get(name)) is not None:
            if name in seen:
                return None, ()
            seen.add(name)
            name, only = alias.target_model, alias.upstream_ids
        model, pin = split_pin(name)
        return model, pin or only

    app_ids_memo: list = [None, None, PublicIds()]  # [snapshot, model lists' state, the IDs]

    def app_ids() -> PublicIds:
        """The IDs apps know the offered models by (app/names.py), worked out again when a model list, the choice of
        models offered, a name or an alias changes. A provider whose list isn't in (just started, or failing) counts
        the models named there: the names are stored, so a name still reaches it as the real ID."""
        targets = [t for t in snapshot.upstreams.values() if t.usable]
        lists = tuple((t.id, catalogs.version(t.id), catalogs.filters.get(t.id)) for t in targets)
        state = (cfg().ids_with_provider, lists)  # the setting changes every ID too
        if app_ids_memo[0] is not snapshot or app_ids_memo[1] != state:

            def offered_by(target: Target) -> Iterable[str]:
                ids = catalogs.ids(target.id)
                if ids is not None:
                    return ids
                return [m for uid, m in snapshot.names.custom if uid == target.id and catalogs.offered(target.id, m)]

            offered = {t.upstream.name: offered_by(t) for t in targets}
            always = cfg().ids_with_provider
            app_ids_memo[:] = [snapshot, state, public_ids(offered, snapshot.names, snapshot.aliases, always)]
        return app_ids_memo[2]

    def app_id(model: str, upstream: str) -> str:
        """The ID apps know ``model`` on ``upstream`` by (``model@upstream`` for one not offered there)."""
        return app_ids().of.get((upstream, model), f"{model}@{upstream}")

    def embedding_slots(candidates: tuple[Candidate, ...]) -> tuple[Candidate, ...]:
        """Candidates using their pool's embedding slots (pool id negated) where it has its own limit."""
        return tuple(
            dataclasses.replace(c, pool_id=-c.pool_id)
            if (pool := snapshot.pools.get(c.pool_id)) is not None and pool.embedding_concurrency
            else c
            for c in candidates
        )

    def unknown_model(
        name: str | None, alias=None, raw: bool = False, only: tuple[int, ...] = ()
    ) -> JSONResponse | None:
        """A 404 with suggestions when no upstream offers ``name`` (only when every upstream's model
        list is known: a list we couldn't fetch proves nothing). ``raw``: hidden models count (an alias
        or QueueRouter's own request names it). ``only``: the upstreams it may go to (none = any)."""
        usable = [t for t in snapshot.upstreams.values() if t.usable and (not only or t.id in only)]
        if not name or not usable:
            return None
        lists = [catalogs.ids(t.id, raw=raw or alias is not None) for t in usable]
        if any(ids is None for ids in lists) or any(name in ids for ids in lists):
            return None
        known = sorted({m for ids in lists for m in ids} | set(snapshot.aliases))
        close = difflib.get_close_matches(name, known, n=3, cutoff=0.6)
        hint = f"; did you mean {', '.join(close)}?" if close else "; GET /v1/models lists the models you can use"
        what = f"alias '{alias.name}' points to '{name}', which" if alias else f"model '{name}'"
        return error_response(f"{what} is not offered by any upstream{hint}", 404, "model_not_found")

    def request_lane(headers: Mapping[str, str], client: ClientKey) -> int:
        """Client's priority, optionally lowered (never raised) by X-QueueRouter-Priority."""
        lane = LANES[client.priority]
        wanted = headers.get("x-queuerouter-priority", "").strip().lower()
        if wanted in PRIORITIES:
            lane = max(lane, LANES[wanted])
        return lane

    def estimate_wait_ms(position: int) -> int:
        """Rough wait before a request at ``position`` starts, from recent upstream durations."""
        if position <= 0 or queue.max_concurrency <= 0:
            return 0
        return round(math.ceil(position / queue.max_concurrency) * stats.avg_upstream_ms())

    def queue_state() -> dict:
        return {
            "active": queue.active,
            "queued": queue.queued,
            "max_concurrency": queue.max_concurrency,
            "oldest_wait_s": round(queue.oldest_wait_s(), 1),
            **queue.snapshot(),
        }

    def upstream_info() -> list[dict]:
        active = queue.snapshot()["upstreams_active"]
        return [
            {
                "id": t.id,
                "name": t.upstream.name,
                "pool": t.pool.name,
                "usable": t.usable,
                "active": active.get(t.id, 0),
                **circuits.describe(t.id),
                **{f"catalog_{k}": v for k, v in catalogs.describe(t.id).items()},
                "catalog_offered": len(catalogs.ids(t.id) or ()),
            }
            for t in snapshot.upstreams.values()
        ]

    def inflight_view() -> list[dict]:
        """Requests queued or running now, longest first (for the dashboard's Now panel)."""
        now = time.monotonic()
        rows = []
        for request_id, rlog in list(inflight.items()):
            elapsed = now - rlog.started
            if elapsed > 6 * 3600:  # never finished (shouldn't happen): don't show it forever
                inflight.pop(request_id, None)
                continue
            f = rlog.fields
            rows.append(
                {
                    "id": request_id,
                    "client": f["client"],
                    "label": snapshot.names.of_request(f["model"], f["target_model"], f["upstream"]),
                    "model": f["target_model"] or f["model"],
                    "upstream": f["upstream"],
                    "stage": f.get("stage") or ("queued" if f["queue_ms"] is None else "running"),
                    "elapsed_ms": round(elapsed * 1000),
                    "queue_ms": f["queue_ms"],
                    "ttft_ms": f["ttft_ms"],
                    "stream": f["stream"],
                    "retries": f["retries"],
                    "error": f["error"],
                    "user_agent": f["user_agent"],
                    "sent_user_agent": f["sent_user_agent"],
                    # the rest is for the Requests page's live "Now" table (same columns as its list)
                    "ts": time.time() - elapsed,
                    "priority": f["priority"],
                    "requested_model": f["model"],
                    "alias": f.get("alias"),
                    "fast": f.get("fast"),
                    "target_model": f["target_model"],
                    "tags": f["tags"],
                    "compaction": f["compaction"],
                    "council": f.get("council"),
                    "client_headers": f.get("client_headers"),
                    "role": f.get("role"),
                    "parent": f.get("parent"),
                    "position": f["position"],
                    "estimate": f.get("estimate"),
                    "path": f["path"],
                }
            )
        rows.sort(key=lambda r: -r["elapsed_ms"])
        return rows[:50]

    def live_signature() -> tuple:
        """Changes whenever the dashboard would look different (cheap: checked 4x a second)."""
        stages = tuple(
            (rid, r.fields["queue_ms"] is None, r.fields["ttft_ms"] is None, r.fields["retries"])
            for rid, r in inflight.items()
        )
        return (queue.active, queue.queued, sum(stats.outcomes.values()), stages, usage_version[0], snapshot.mode)

    def live_brief() -> dict:
        """What the Requests and Usage pages need from the live stream. Unlike live_state, it reads no database."""
        return {"inflight": inflight_view(), "usage_version": usage_version[0]}

    def live_state(full_history: bool = True) -> dict:
        state = queue_state()
        pool_names = {p.id: p.name for p in snapshot.pools.values()}
        pool_names.update({-p.id: f"{p.name} (embeddings)" for p in snapshot.pools.values()})
        state["pools"] = {pool_names.get(pid, str(pid)): v for pid, v in state["pools"].items()}
        state.pop("upstreams_active", None)
        return {
            "version": __version__,
            "configured": snapshot.configured,
            "upstream": ", ".join(t.upstream.name for t in snapshot.upstreams.values() if t.usable) or None,
            "upstreams": upstream_info(),
            "mode": snapshot.mode,
            "maintenance_message": snapshot.maintenance_message,
            "modes": MODES,
            "rate_limits": {
                key.name: limiter.usage(key.name) for key in snapshot.clients.values() if key.policy.rate_limited
            },
            **state,
            **stats.snapshot(),
            "recent": [
                {**r, "label": snapshot.names.of_request(r.get("model"), r.get("target_model"), r.get("upstream"))}
                for r in list(stats.recent)[-25:]
            ],
            "runs": runs.snapshot(),
            "alerts_unread": store.unread_notifications(),
            "history": list(history) if full_history else list(history)[-5:],  # live updates: the latest only
            "inflight": inflight_view(),
            "usage_version": usage_version[0],
        }

    async def probe(base_url: str, api_key: str) -> tuple[bool, str]:
        """Admin 'Test' button: can we list models with this URL and key?"""
        try:
            models = await fetch_models(app.state.client, base_url, api_key)
        except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
            return False, f"{type(exc).__name__}: {exc}"[:300]
        sample = ", ".join(m["id"] for m in models[:5])
        return True, f"OK — {len(models)} models" + (f" (e.g. {sample})" if sample else "")

    def models_by_upstream() -> dict[str, list[str]]:
        return {t.upstream.name: sorted(catalogs.ids(t.id) or []) for t in snapshot.upstreams.values()}

    def model_choices() -> list[dict]:
        """Every model the upstreams list (hidden ones too: aliases may use them) and every alias, for the
        alias editor's pickers: id, the upstreams offering it, its context, hidden, alias."""
        rows: dict[str, dict] = {}
        per_upstream: dict[str, list[dict]] = {}  # model -> one pinned choice per upstream ("model@upstream")
        for target in snapshot.upstreams.values():
            for model in catalogs.models(target.id, raw=True):
                row = rows.setdefault(
                    model["id"], {"id": model["id"], "upstreams": [], "context": None, "hidden": True, "alias": False}
                )
                row["upstreams"].append(target.upstream.name)
                offered = catalogs.offered(target.id, model["id"])
                row["hidden"] = row["hidden"] and not offered
                known = model_limits(context_sizes.apply(model["id"], target.id, model), [target.pool.context_cap])
                if known:
                    row["context"] = max(row["context"] or 0, known["context"])
                per_upstream.setdefault(model["id"], []).append(
                    {
                        "id": f"{model['id']}@{target.upstream.name}",
                        "label": snapshot.names.label(model["id"], target.upstream.name),
                        "upstreams": [f"only {target.upstream.name}"],
                        "context": known["context"] if known else None,
                        "hidden": not offered,
                        "alias": False,
                    }
                )
        for row in rows.values():
            row["label"] = snapshot.names.label_on(row["id"], row["upstreams"])
        for model_id, pinned in per_upstream.items():
            # offered by several upstreams, or an alias has its name (the bare choice is the alias): a choice names one
            if len(pinned) > 1 or model_id in snapshot.aliases:
                rows.update({p["id"]: p for p in pinned})
        models = {model_id: row["context"] for model_id, row in rows.items()}
        for alias in snapshot.aliases.values():
            first, _ = first_model(alias.name)  # what it sends to first (an alias may be another's model or fallback)
            rows[alias.name] = {
                "id": alias.name,
                "label": alias.name,
                "upstreams": [],
                "context": models.get(first or ""),
                "hidden": False,
                "alias": True,
            }
        return sorted(rows.values(), key=lambda r: (r["alias"], r["label"].lower()))

    def model_label(name: str | None, upstream: str | None = None) -> str:
        """``Provider|name`` for a model as aliases and jobs name it: on that upstream, the one it's pinned to, or
        every upstream listing it."""
        bare, pin = split_pin(name)
        if upstream or pin or not bare or bare in snapshot.aliases:
            return snapshot.names.label(name, upstream)
        listing = [t.upstream.name for t in snapshot.upstreams.values() if bare in (catalogs.ids(t.id, raw=True) or ())]
        return snapshot.names.label_on(bare, listing)

    async def upstream_models(upstream_id: int) -> list[str] | None:
        """Every model the upstream lists, hidden ones too (Upstreams page > choose models); None if its
        list can't be fetched."""
        target = snapshot.upstreams.get(upstream_id)
        if target is None:
            return None
        if catalogs.stale(target.id, cfg().models_cache_s):
            await refresh_catalog(target)
        ids = catalogs.ids(target.id, raw=True)
        return sorted(ids, key=str.lower) if ids is not None else None

    def context_table() -> list[dict]:
        """One row per model on a provider: what it reports, what was learned from its errors, the plan cap, your
        size and the one in use (None = unknown), and the output size in use with where it comes from; plus one row
        for a size set for every provider. For the Models page."""
        entries: dict[tuple[int, str], dict] = {}
        for target in snapshot.upstreams.values():
            for model in catalogs.models(target.id):
                entries[(target.id, model["id"])] = model
        learned = set(context_sizes.learned) | set(context_sizes.learned_output)
        keys = set(entries) | {k for k in learned if k[0] in snapshot.upstreams}
        keys |= {k for k in context_sizes.manual if k[0] == EVERY or k[0] in snapshot.upstreams}
        rows = []
        for upstream_id, model_id in keys:
            target = snapshot.upstreams.get(upstream_id)
            name = target.upstream.name if target else None
            entry = entries.get((upstream_id, model_id))
            reported = model_limits(entry, []) if entry else None
            caps = [target.pool.context_cap] if target else []
            used = model_limits(sized(model_id, target, entry), caps) if target else None
            output, source = output_source(model_id, target, entry) if target else (None, "")
            _, from_where = context_source(model_id, target, entry) if target else (None, "")
            rows.append(
                {
                    "model": model_id,
                    "upstream_id": upstream_id,
                    "label": snapshot.names.label(model_id, name),
                    "reported": reported["context"] if reported else None,
                    "learned": context_sizes.learned.get((upstream_id, model_id)),
                    "learned_output": context_sizes.learned_output.get((upstream_id, model_id)),
                    "cap": target.pool.context_cap if target else None,
                    "manual": context_sizes.manual.get((upstream_id, model_id)),
                    "context": used["context"] if used else None,
                    "context_source": from_where,
                    "output": used["output"] if used else output,  # what opencode is told (unknown: the default)
                    "output_source": source if output is not None else "default",
                    "every": target is None,
                }
            )
        return sorted(rows, key=lambda r: r["label"].lower())

    def name_table() -> list[dict]:
        """Every model on a provider, its custom name and the ID apps know it by (None: not offered there), and what
        has that name already when it can't be the ID, for the Models page."""
        keys = {(t.id, m["id"]) for t in snapshot.upstreams.values() for m in catalogs.models(t.id)}
        keys |= {k for k in snapshot.names.custom if k[0] in snapshot.upstreams}
        ids = app_ids()
        rows = []
        for upstream_id, model_id in keys:
            upstream = snapshot.upstreams[upstream_id].upstream.name
            rows.append(
                {
                    "upstream_id": upstream_id,
                    "upstream": upstream,
                    "model": model_id,
                    "name": snapshot.names.custom.get((upstream_id, model_id), ""),
                    "app_id": ids.of.get((upstream, model_id)),
                    "clash": ids.clashes.get((upstream, model_id)),
                }
            )
        return sorted(rows, key=lambda r: (r["upstream"].lower(), r["model"].lower()))

    async def refresh_prices() -> bool:
        return await prices.refresh(app.state.client)

    async def refresh_scores() -> bool:
        score_attempt[0] = time.time()
        return bool(cfg().rank_key) and await scores.refresh(app.state.client, cfg().rank_key)

    def order_costs(names: Iterable[str], overrides: dict, mix: tuple[float, float, float]) -> dict[str, float]:
        """What each model ("model@upstream") or alias costs per million tokens of the usual token mix, the price
        opencode shows, for putting equal scores cheapest first: a plan nothing extra; unknown isn't there."""
        targets = [t for t in snapshot.upstreams.values() if t.usable]
        entries = {(t.id, e["id"]): e for t in targets for e in catalogs.models(t.id, raw=True)}
        costs = {}
        for name in names:
            alias = snapshot.aliases.get(name)
            if alias and alias.council != "off":  # several calls: no price, as in opencode
                continue
            model, ids = first_model(name)
            on = [t for t in targets if (not ids or t.id in ids) and (t.id, model) in entries]
            if price := model_price(model, [(t, entries[(t.id, model)]) for t in on], overrides):
                costs[name] = 0.0 if price.source == "plan" else blended_price(price, mix)
        return costs

    def strength_order(
        names: list[str], manual: dict[tuple[int, str], float], costs: Mapping[str, float] | None = None
    ) -> tuple[list[tuple[str, str]], dict[str, dict]]:
        """opencode order of models and aliases ([(name, number prefix)]) and why ({name: score, source}): your
        own score first, else the index, looked up by the custom name (fine-tunes get their base model's); equal
        scores, and models without one, cheapest first (``costs``), then by name; aliases without one come first.
        ``names``: "model@upstream" and alias names."""
        index, info, ranked, first, rest = cfg().rank_index, {}, [], [], []
        for name in names:
            bare, pin = split_pin(name)
            yours = manual.get((pin[0], bare)) if pin else None
            if yours is None and not (pin and bare in snapshot.aliases):  # an alias's own is under its name
                yours = manual.get((EVERY, bare or ""))
            if yours is not None:
                info[name] = {"score": yours, "source": "yours", "inherited": False}
                ranked.append((name, yours))
            elif name in snapshot.aliases:
                info[name] = {"score": None, "source": "alias", "inherited": False}
                first.append(name)
            elif (hit := index_book()[0].score(snapshot.names.name(name), index)) is not None:
                info[name] = {"score": hit[0], "source": hit[1], "inherited": hit[2]}
                ranked.append((name, hit[0]))
            else:
                info[name] = {"score": None, "source": "", "inherited": False}
                rest.append(name)

        def tie(name: str) -> tuple:
            return (costs or {}).get(name, math.inf), snapshot.names.name(name).casefold(), name

        return ranking.numbered(ranked, first, rest, tie), info

    def index_book() -> tuple[ranking.Scores, str]:
        """The strength index in use: Artificial Analysis's own (with a key), else its scores as OpenRouter's
        public list carries them."""
        if scores.models:
            return scores, ""
        if reference_scores.fetched_at != reference.fetched_at:
            reference_scores.use(reference.index_entries(), reference.fetched_at)
        return reference_scores, "OpenRouter"

    def thinking_for(model_id: str, pairs: list, manual: dict) -> thinking_mod.Thinking | None:
        """A model's thinking levels: yours, else what the upstream's own list says, else the reference list
        by name; shaped for how that upstream is asked (app/thinking.py)."""
        yours = next((manual[(t.id, model_id)] for t, _ in pairs if (t.id, model_id) in manual), None)
        yours = manual.get((EVERY, model_id)) if yours is None else yours
        if yours is not None:
            efforts = thinking_mod.ordered(yours.split(","))
            return thinking_mod.Thinking(thinking_mod.levels(efforts), None, "yours") if efforts else None
        for target, entry in pairs:
            native = claude.native(target.upstream)  # Claude's own levels, which its model list states
            upstream = target.upstream
            chosen = upstream.thinking_style
            style = "claude" if native else thinking_mod.style_of(upstream.base_url, entry, upstream.preset, chosen)
            if style in ("none", "fixed"):  # no levels to offer there
                continue
            if native:
                found = thinking_mod.from_claude(entry)
            elif style == "refuseless":  # its own list states each model's levels
                found = thinking_mod.from_refuseless(entry)
            else:  # an OpenRouter-style block, else Claude's own form (Meridian lists its Claude models that way)
                found = thinking_mod.from_block(
                    entry.get("reasoning"), entry.get("supported_parameters") or ()
                ) or thinking_mod.from_claude(entry)
            source = target.upstream.name
            if found is None or found == ("none", "high"):  # nothing, or only on / off: the reference may know more
                ref = reference.thinking(snapshot.names.name(model_id, target.upstream.name))
                known_api = ("openai", "openrouter", "claude", "synthetic")  # its levels are those of the model
                known = style in known_api or chosen == style  # or it was chosen by hand for this upstream
                if ref is not None and style != "refuseless" and (found is not None or known):
                    found, source = ref, "OpenRouter (reference)"
            if found is None or (style == "unknown" and source != target.upstream.name):
                continue  # an unknown API: only levels its own list states
            if variants := thinking_mod.for_style(style, found):
                return thinking_mod.Thinking(variants, found[1], source)
        return None

    def ranking_table() -> dict:
        """The Models page's strength section: every model on a provider and every alias, its score and place."""
        keys = {f"{m}@{upstream}" for upstream, ids in models_by_upstream().items() for m in ids}
        names = sorted(keys | set(snapshot.aliases))
        costs = order_costs(names, store.list_model_prices(), read_mix() if mix_due() else mix_read["mix"])
        order, info = strength_order(names, store.list_model_scores(), costs)
        rows = []
        for key, prefix in order:
            model, pin = split_pin(key)
            upstream = snapshot.names.unpin(key)[1]
            rows.append(
                {
                    "model": model,
                    "upstream_id": pin[0] if pin else EVERY,
                    "label": snapshot.names.label(key),
                    "name": snapshot.names.name(key),
                    "upstream": upstream,
                    "prefix": prefix,
                    **info[key],
                }
            )
        book, via = index_book()
        return {
            "rows": rows,
            "index": cfg().rank_index,
            "enabled": cfg().opencode_rank,
            "has_key": bool(cfg().rank_key),
            "fetched_at": book.fetched_at,
            "count": len(book.models),
            "error": scores.error if book is scores or cfg().rank_key else reference.error,
            "via": via,
        }

    def thinking_table() -> dict:
        """The Models page's thinking section: per model on a provider, the levels found (and where), and yours."""
        manual = store.list_model_thinking()
        rows = []
        for target in snapshot.upstreams.values():
            if target.usable:
                for entry in catalogs.models(target.id):
                    model = entry["id"]
                    rows.append(
                        {
                            "model": model,
                            "upstream_id": target.id,
                            "label": snapshot.names.label(model, target.upstream.name),
                            "found": thinking_for(model, [(target, entry)], {}),
                            "yours": manual.get((target.id, model), manual.get((EVERY, model))),
                        }
                    )
        rows.sort(key=lambda r: r["label"].lower())
        return {
            "rows": rows,
            "fetched_at": reference.fetched_at,
            "count": len(reference.models),
            "error": reference.error,
        }

    async def model_check(upstream_id: int) -> dict | None:
        """What an upstream's model list says about each model, field by field with what QueueRouter reads it as
        (app/modelcheck.py), and what QueueRouter uses for the model with where that comes from: the Upstreams
        page's "Check models". None if the upstream is gone; "listed" False when its list can't be fetched."""
        target = snapshot.upstreams.get(upstream_id)
        if target is None:
            return None
        if catalogs.stale(target.id, cfg().models_cache_s):
            await refresh_catalog(target)
        upstream = target.upstream
        native = claude.native(upstream)
        manual = await asyncio.to_thread(store.list_model_thinking)
        overrides = await asyncio.to_thread(store.list_model_prices)
        rows = []
        for entry in catalogs.models(target.id, raw=True):
            model = entry["id"]
            read = modelcheck.fields(entry)
            style = (
                "claude"
                if native
                else thinking_mod.style_of(upstream.base_url, entry, upstream.preset, upstream.thinking_style)
            )
            levels = thinking_for(model, [(target, entry)], manual)
            context, context_from = context_source(model, target, entry)
            output, output_from = output_source(model, target, entry)
            said = thinking_mod.takes_images(entry)
            images = said if said is not None else reference.images(snapshot.names.name(model, upstream.name))
            kind = media_mod.kind(model, entry) or media_mod.audio_kind(model)
            price = price_on(model, target, entry, overrides)
            if kind:
                cost, cost_from = media_mod.price_text(model, kind), "QueueRouter's table (the provider's list prices)"
            elif price is None:
                cost, cost_from = "", ""
            elif price.source == "plan":
                cost, cost_from = "nothing extra", "the pool's monthly plan"
            else:
                cost = f"${price.input:g} in · ${price.cached_input:g} cached · ${price.output:g} out, per million"
                cost_from = price.source
            rows.append(
                {
                    "id": model,
                    "label": snapshot.names.label(model, upstream.name),
                    "offered": catalogs.offered(target.id, model),
                    "added": model in catalogs.extras.get(target.id, ()),
                    "fields": read,
                    "unread": modelcheck.unread(read),
                    "uses": [
                        ("Context", f"{context:,}" if context else "", context_from),
                        ("Longest answer", f"{output:,}" if output else "", output_from),
                        ("Thinking levels", levels.summary if levels else "", levels.source if levels else ""),
                        (
                            "Reads images",
                            {True: "yes", False: "no"}.get(images, ""),
                            "" if images is None else "its list" if said is not None else "OpenRouter (reference)",
                        ),
                        ("Makes", kind or "text", "its list" if media_mod.kind("", entry) else "its name"),
                        ("Price", cost, cost_from),
                    ],
                    "style": style,
                    "testable": kind is None and style not in levelcheck.UNTESTABLE,  # a chat model, asked a way
                }
            )
        rows.sort(key=lambda r: r["id"].lower())
        styles = sorted({r["style"] for r in rows})
        return {
            "upstream": upstream,
            "listed": catalogs.ids(target.id, raw=True) is not None,
            "rows": rows,
            "styles": styles,
            "bare": sum(
                1 for r in rows if not any(f["use"] not in (modelcheck.PLAIN, modelcheck.UNREAD) for f in r["fields"])
            ),
        }

    async def thinking_test(request: Request, upstream_id: int, model: str) -> dict | None:
        """A live test of ``model``'s thinking levels on an upstream (app/levelcheck.py): its requests go through the
        normal pipeline to that upstream only, as they are, as QueueRouter's own ("model check" on the Requests
        page). None if the upstream or the model isn't there."""
        target = snapshot.upstreams.get(upstream_id)
        entry = next((m for m in catalogs.models(upstream_id, raw=True) if m["id"] == model), None)
        if target is None or entry is None:
            return None
        upstream = target.upstream
        style = thinking_mod.style_of(upstream.base_url, entry, upstream.preset, upstream.thinking_style)
        style = "claude" if claude.native(upstream) else style
        probes = levelcheck.plan(f"{model}@{upstream.name}", style)
        if not probes:
            return {"upstream": upstream, "model": model, "reason": levelcheck.UNTESTABLE[style], "results": []}
        asker = ClientKey("model check", "", "low")
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "headers": [],
            "client": (client_ip(request, bootstrap.trusted_proxies), 0),
            "server": None,
            "scheme": "http",
            "root_path": "",
            "http_version": "1.1",
        }
        headers = {
            "content-type": "application/json",
            "x-queuerouter-role": "thinking test",
            "x-queuerouter-tags": "check",
        }

        async def ask(probe: levelcheck.Probe) -> levelcheck.Result:
            try:
                response = await serve(
                    Request(scope, _never_disconnects),
                    asker,
                    "chat/completions",
                    json.dumps(probe.body).encode(),
                    headers,
                    "",
                    allow_defer=False,
                    allow_council=False,
                    internal=True,
                    raw=True,
                )
            except Exception as exc:  # one probe failing isn't the test failing
                return levelcheck.Result(probe, 502, f"{type(exc).__name__}: {exc}"[:300])
            if isinstance(response, StreamingResponse):
                return levelcheck.Result(probe, 502, "a streamed answer")
            return levelcheck.read(probe, response.status_code, bytes(response.body))

        results = list(await asyncio.gather(*(ask(probe) for probe in probes)))
        return {
            "upstream": upstream,
            "model": model,
            "reason": "",
            "results": results,
            "found": levelcheck.verdict(results, style),
        }

    async def client_opencode_config(request: Request, client_name: str) -> dict | None:
        """The same config /v1/opencode-config gives that client (for the admin download)."""
        client = next((c for c in snapshot.clients.values() if c.name == client_name), None)
        if client is None:
            return None
        return provider_config(public_base(request), await opencode_models(client))

    async def playground(request: Request, client_name: str, body: bytes) -> Response:
        """Admin Playground: a chat request *as* a client, through the normal pipeline."""
        client = next((c for c in snapshot.clients.values() if c.name == client_name), None)
        if client is None:
            return error_response(f"no enabled client named '{client_name}'", 404, "unknown_client")
        headers = {"content-type": "application/json", "x-queuerouter-tags": "playground"}
        return await serve(request, client, "chat/completions", body, headers=headers)

    mount_admin(
        app,
        AdminContext(
            store,
            bootstrap,
            reload,
            live_state,
            probe,
            upstream_info,
            models_by_upstream,
            prices,
            refresh_prices,
            playground,
            client_opencode_config,
            alerts,
            lambda: app.state.restart(),
            lambda name: monthly.used(name),
            live_signature,
            live_brief,
            context_table,
            upstream_models,
            model_choices,
            model_check,
            thinking_test,
            scores,
            refresh_scores,
            ranking_table,
            thinking_table,
            name_table,
            lambda: snapshot.names,
            model_label,
            lambda request: public_base(request),
            guard,
        ),
    )

    def body_limit(path: str) -> int | None:
        """Max request body per path (see app/bodylimit.py). /v1 JSON bodies are checked by
        read_body instead, which answers in the OpenAI error format."""
        if path == "/admin/backup/restore":  # owner-only; checked before the body is read
            return MAX_UPLOAD_BYTES
        if path.startswith("/admin"):
            return ADMIN_MAX_BODY
        if path == "/v1/files" or path.startswith("/mcp"):  # MCP: input images may come inline
            return int(cfg().max_body_mb * 1024 * 1024)
        return None

    app.add_middleware(BodyLimit, limit_for=body_limit)

    # -- the attempt loop ----------------------------------------------------------------

    def step(adm: Admission, keepalive: float) -> float:
        """How long to wait for a slot before the next keep-alive / deadline check."""
        if adm.deadline is None:
            return keepalive
        return max(0.0, min(keepalive, adm.deadline - time.monotonic()))

    def can_retry(adm: Admission, retries: int, target: Target | None = None) -> bool:
        if adm.expired():
            return False
        # The client's and the upstream's own limits win over the global one; the lower counts.
        upstream_limit = target.upstream.max_retries if target else None
        budgets = [b for b in (adm.policy.max_retries, upstream_limit) if b is not None] or [cfg().max_retries]
        finite = [b for b in budgets if b >= 0]  # -1 = keep retrying
        return not finite or retries < min(finite)

    def fit_level(
        adm: Admission, payload: dict, target: Target, entry: dict | None, hint: str | None, native: bool
    ) -> None:
        """The thinking level a request asks for, fitted to the model's levels on ``target`` (yours on the Models
        page, its provider's list, or the reference): one it doesn't have becomes the nearest it has, from below, so
        "max" is its highest, whether the app asked for it or an alias's or client's rule forces it. An app that says
        only how hard to think (``hint``: Claude Code's effort) gets the nearest level, and nothing for a model whose
        levels aren't known. Claude's own API fits its levels itself (app/claude.py). A lowered level is noted on
        the Requests page."""
        asked = payload.get("reasoning_effort")
        if asked is None:
            if not hint:
                return
        elif native or not isinstance(asked, str):
            return
        model = str(payload.get("model") or "")
        found = thinking_for(model, [(target, entry or {})], store.list_model_thinking())
        values = [value for _, value in found.variants] if found else []
        if not values:
            return
        if asked is None:
            if level := thinking_mod.nearest(values, hint):
                payload["reasoning_effort"] = level
            return
        wanted = "none" if asked.lower() == "off" else asked.lower()
        if wanted in values:
            payload["reasoning_effort"] = wanted
            return
        if (level := thinking_mod.nearest(values, wanted)) and level != wanted:
            payload["reasoning_effort"] = level
            adm.rlog.fields["thinking"] = f"{asked} → {level} (the nearest {model} has on {target.upstream.name})"

    def speaks_claude(adm: Admission, target: Target) -> bool:
        return adm.path == "chat/completions" and claude.native(target.upstream)

    def own_api(adm: Admission, target: Target) -> str | None:
        """The path, when a request to it goes to its provider's own API instead (Qwen Cloud: images, video,
        speech; app/media.py)."""
        return adm.path if adm.path in media_mod.QWEN_ENDPOINTS and media_mod.qwen(target.upstream) else None

    async def own_answer(own: str, adm: Admission, target: Target, response: httpx.Response) -> httpx.Response:
        """A provider's own API's answer (own_api) in the form the app asked for."""
        payload = json.loads(adm.body)
        if own in media_mod.IMAGE_PATHS:  # its images, fetched when asked as base64
            return await media_mod.image_answer(response, app.state.client, payload)
        if own == media_mod.VIDEO_PATH:  # its task, as a job of QueueRouter's (OpenRouter's form)
            return await video_started(adm, target, response)
        if own == media_mod.SPEECH_PATH:  # the audio itself
            return await media_mod.speech_answer(response, app.state.client, payload)
        return await media_mod.transcription_answer(response, payload)

    async def video_started(adm: Admission, target: Target, response: httpx.Response) -> httpx.Response:
        """Qwen's new task as a job of QueueRouter's: kept with whose it is (polls and the video go to the same
        upstream, for that client only), answered in OpenRouter's form."""
        try:
            content = await response.aread()
        finally:
            await response.aclose()
        if response.status_code != 200:
            return media_mod.error_answer(response, content)
        output = media_mod.task_of(content).get("output") or {}
        task_id = output.get("task_id") if isinstance(output, dict) else None
        if not isinstance(task_id, str) or not task_id:
            return media_mod.error_answer(httpx.Response(502, request=response.request), content)
        payload = json.loads(adm.body)
        job_id = f"video-{uuid.uuid4().hex}"
        job = {
            "id": job_id,
            "client": adm.client,
            "upstream_id": target.id,
            "model": str(payload.get("model") or ""),
            "task_id": task_id,
            "alias": adm.rlog.fields.get("alias") or adm.rlog.fields.get("model"),
            "audio": payload.get("generate_audio") is True,
        }
        await asyncio.to_thread(store.add_media_job, job)
        status = media_mod.STATUSES.get(str(output.get("task_status")), "pending")
        answer = media_mod.job(job_id, status, bootstrap.public_url or "")  # its address, if PUBLIC_URL is set
        return httpx.Response(200, json=answer, request=response.request)

    def build_request(adm: Admission, target: Target) -> httpx.Request:
        s = cfg()
        native = speaks_claude(adm, target)
        own = own_api(adm, target)
        filmed = own == media_mod.VIDEO_PATH
        path = "messages" if native else adm.path
        url = f"{target.upstream.base_url}/{path}" + (f"?{adm.query}" if adm.query else "")
        if own:
            url = f"{media_mod.api_root(target.upstream.base_url)}/{media_mod.QWEN_ENDPOINTS[own]}"
        body = adm.body
        # how hard to think, not one of the model's levels (Claude Code's effort, from /v1/messages): the nearest one
        hint = adm.headers.get("x-queuerouter-effort") if adm.path == "chat/completions" else None
        thinking = bool(body) and (b'"reasoning_effort"' in body or bool(hint))  # asked as this provider understands
        # Claude reads images; others may not (an image or video request's images are what it's made from)
        images = bool(body) and not native and not own and b'"image_url"' in body
        fast = adm.fast and not native and is_synthetic(target.upstream.preset, target.upstream.base_url)
        sent_fast = False
        if own:
            try:
                sent = json.loads(body or b"")
            except ValueError:
                sent = None
            if not isinstance(sent, dict):  # e.g. OpenAI's multipart edits: Qwen takes the images as links
                raise media_mod.Unsupported("send this request to this provider as JSON (images and audio as links)")
        if (
            body and not adm.raw and (native or own or target.upstream.params or thinking or images or fast)
        ):  # this provider's own rules (e.g. fields it rejects); not for a request sent as it is (a level test)
            try:
                payload = json.loads(body)
            except ValueError:
                payload = None
            if isinstance(payload, dict):
                apply_rules(payload, rules_of(target.upstream.params), {})
                if own:
                    if own == media_mod.SPEECH_PATH and media_mod.named_voice(payload) is None:
                        # no voice, or one of OpenAI's: the model's own first voice (another model's is refused)
                        if first := voices.default(str(payload.get("model") or "")):
                            payload["voice"] = first
                    payload = media_mod.qwen_request(own, payload)
                elif native or thinking or images:
                    entry = next(
                        (m for m in catalogs.models(target.id, raw=True) if m.get("id") == payload.get("model")), None
                    )
                    if images and text_only(str(payload.get("model") or ""), target, entry):
                        payload = council_mod.without_images(payload)  # a note, rather than the provider's 400
                    if thinking:
                        fit_level(adm, payload, target, entry, hint, native)
                    if native:
                        payload = claude.request(payload, entry)
                    else:
                        chosen = target.upstream.thinking_style
                        style = thinking_mod.style_of(target.upstream.base_url, entry, target.upstream.preset, chosen)
                        thinking_mod.translate(payload, style)
                model_id = payload.get("model")
                if fast and isinstance(model_id, str) and model_id:  # Synthetic's fast mode, by the model's name
                    payload["model"] = model_id if model_id.startswith(FAST_PREFIX) else FAST_PREFIX + model_id
                    sent_fast = True
                body = json.dumps(payload).encode()
        adm.rlog.fields["fast"] = 1 if sent_fast else None  # set on every attempt: the step after it goes as it is
        headers = upstream_headers(adm.headers, target.api_key)
        if native:
            headers = claude_headers(headers, target.api_key)
        if filmed:  # Qwen makes videos as tasks only
            headers["X-DashScope-Async"] = "enable"
        original_ua = next((v for k, v in headers.items() if k.lower() == "user-agent"), "")
        user_agent = outgoing_user_agent(
            (adm.policy.ua_mode, adm.policy.ua_template),
            (target.upstream.ua_mode, target.upstream.ua_template),
            {
                "original": original_ua,
                "client": adm.client,
                "priority": LANE_NAMES[adm.lane],
                "model": adm.rlog.fields["target_model"] or adm.rlog.fields["model"] or "",
                "upstream": target.upstream.name,
                "version": __version__,
            },
        )
        # set on every attempt, so a fallback to an upstream without a rule clears it
        adm.rlog.fields["sent_user_agent"] = user_agent if user_agent not in (None, original_ua) else None
        if user_agent is not None:
            headers = {k: v for k, v in headers.items() if k.lower() != "user-agent"}
            headers["user-agent"] = user_agent
        return app.state.client.build_request(
            adm.method,
            url,
            content=body or None,
            headers=headers,
            timeout=httpx.Timeout(
                connect=s.upstream_connect_timeout_s, read=s.upstream_read_timeout_s, write=30, pool=None
            ),
        )

    async def attempts(adm: Admission) -> AsyncIterator[Queued | Waiting | Backoff | Got | Failed | None]:
        """Queue for a slot, send, retry and fail over. Yields progress events, then exactly one
        ``Got`` / ``Failed`` (or ``None`` on a queue timeout). The granted slot is held until the
        consumer closes this generator, i.e. after the response has been fully forwarded."""
        ticket = None
        if not adm.place:
            adm.place.extend([None, None, 0.0])
        place = adm.place  # where the request first queued, and how long it has waited in the queue in all
        excluded: set[int] = set()
        retries = 0
        verdict = False
        model = body_model(adm.body)
        try:
            blocked = {c.upstream_id for c in adm.candidates if quota_blocked(c.upstream_id, model)}
            if blocked and blocked >= {c.upstream_id for c in adm.candidates}:  # fail fast, no slot needed
                names = ", ".join(
                    sorted(snapshot.upstreams[u].upstream.name for u in blocked if u in snapshot.upstreams)
                )
                yield Failed(
                    429, f"the quota for {model} is used up on {names}; try again later", "upstream_quota_exhausted"
                )
                return
            excluded |= blocked
            while True:
                if snapshot.mode == "maintenance":  # e.g. failing over after maintenance began: don't queue again
                    yield Failed(
                        503, snapshot.maintenance_message or "QueueRouter is in maintenance mode", "maintenance"
                    )
                    return
                pool = tuple(c for c in adm.candidates if c.upstream_id not in excluded) or adm.candidates
                preferred = sticky_upstream(adm.session)
                ticket = queue.enqueue(
                    adm.request_id,
                    adm.client,
                    adm.lane,
                    adm.session,
                    pool,
                    place[0],
                    place[1],
                    preferred=preferred if preferred not in excluded else None,
                    prefer_wait_s=cfg().affinity_wait_s,
                )
                queued_at = time.monotonic()
                verdict = False
                if place[0] is None:
                    place[0], place[1] = ticket.enqueued_at, ticket.seq
                    if not ticket.granted:
                        yield Queued(queue.position(ticket))
                keepalive = keepalive_s()
                while not await queue.wait(ticket, step(adm, keepalive)):
                    if ticket.future.cancelled():  # evicted: maintenance mode
                        message = snapshot.maintenance_message or "QueueRouter is in maintenance mode"
                        yield Failed(503, message, "maintenance")
                        return
                    max_wait = adm.policy.queue_timeout_s or cfg().max_queue_wait_s
                    waited = place[2] + time.monotonic() - queued_at  # in the queue only, not at upstreams
                    if (max_wait and waited >= max_wait) or adm.expired():
                        yield None
                        return
                    # every upstream it could use was disabled or removed meanwhile: it would wait forever
                    if not any(
                        (t := snapshot.upstreams.get(c.upstream_id)) is not None and t.upstream.enabled for c in pool
                    ):
                        yield Failed(503, "no enabled upstream can serve this request now", "not_configured")
                        return
                    yield Waiting(queue.position(ticket), waited)
                await queue.apply_spacing(ticket)
                place[2] += time.monotonic() - queued_at
                adm.rlog.fields["queue_ms"] = round(place[2] * 1000)

                target = snapshot.upstreams.get(ticket.target.upstream_id)
                if target is None:  # removed by an admin while we waited
                    excluded.add(ticket.target.upstream_id)
                    queue.cancel(ticket)
                    if not candidates_for(None):
                        yield Failed(503, "no upstream configured", "not_configured")
                        return
                    continue
                adm.rlog.fields["upstream"] = target.upstream.name

                while True:  # attempts on this slot
                    headers, response = None, None
                    try:
                        outgoing = build_request(adm, target)
                        adm.rlog.sent_at = time.monotonic()
                        sending = app.state.client.send(outgoing, stream=True)
                        if adm.deadline is not None:  # the key's total time limit holds before the first byte too
                            sending = asyncio.wait_for(sending, max(0.0, adm.deadline - time.monotonic()))
                        response = await sending
                        if speaks_claude(adm, target):
                            response = claude.answer(response)
                        elif own := own_api(adm, target):  # its own API's answer as the one the app asked for
                            response = await own_answer(own, adm, target, response)
                        if adm.rlog.fields["stream"]:  # a non-streamed answer's headers come with all of it
                            adm.rlog.fields["headers_ms"] = round((time.monotonic() - adm.rlog.sent_at) * 1000)
                    except TimeoutError:
                        yield Failed(504, "request exceeded this key's total time limit", "request_timeout")
                        return
                    except (anthropic_api.Unsupported, media_mod.Unsupported) as exc:
                        yield Failed(400, str(exc), "invalid_request")
                        return
                    except (
                        httpx.TransportError,  # any network failure (write errors too), not only the usual ones
                        httpx.InvalidURL,  # a base URL httpx can't use (e.g. "host:8080v1"): this upstream's fault
                    ) as exc:
                        reason = type(exc).__name__
                        adm.rlog.fields["error"] = f"{reason} talking to {target.upstream.name}"[:500]
                    else:
                        status = response.status_code
                        if status in (BUSY_STATUS, OUT_OF_CREDIT_STATUS):
                            try:
                                content = await response.aread()
                            finally:
                                await response.aclose()
                            message, hard, wait = describe_429(content)
                            hard = hard or status == OUT_OF_CREDIT_STATUS  # out of credit: it won't come back soon
                            adm.rlog.fields["error"] = f"{status} from {target.upstream.name}: {message}"[:500]
                            if adm.rlog.fields["fast"]:  # sent fast: the model as it is goes next, not blocked
                                yield Got(Replay(response, content, complete=True), target)
                                return
                            if hard:  # quota used up: waiting won't help
                                block_quota(target.id, model, wait)
                                others = [
                                    c
                                    for c in adm.candidates
                                    if c.upstream_id != target.id
                                    and c.upstream_id not in excluded
                                    and available(c.upstream_id)
                                    and not quota_blocked(c.upstream_id, model)
                                ]
                                if others:
                                    excluded.add(target.id)
                                    queue.cancel(ticket)
                                    if ticket.trial:  # a half-open trial must not stay reserved
                                        circuits.abandon(target.id)
                                    ticket = None
                                    yield Backoff(0, retries, f"quota used up on {target.upstream.name}, failing over")
                                    break
                                yield Failed(status, f"{target.upstream.name}: {message}", "upstream_quota_exhausted")
                                return
                            if can_retry(adm, retries, target):
                                delay = retry_delay(
                                    retries, response.headers, cfg().retry_base_delay_s, cfg().retry_max_delay_s
                                )
                                if wait and "retry-after" not in response.headers:
                                    delay = min(wait, cfg().retry_max_delay_s)
                                retries += 1
                                yield Backoff(delay, retries, f"HTTP 429 ({message[:150]})")
                                continue
                            yield Got(Replay(response, content, complete=True), target)  # pass the 429 through
                            return
                        if status == 404:  # this upstream hasn't got the model (its list unknown): try another
                            others = [
                                c
                                for c in adm.candidates
                                if c.upstream_id not in excluded | {target.id} and available(c.upstream_id)
                            ]
                            if others and not adm.expired():
                                try:
                                    content = await response.aread()
                                except httpx.HTTPError:
                                    content = b""
                                finally:
                                    await response.aclose()
                                note_error(adm.rlog, status, content, target)
                                circuits.success(target.id)  # it answered: not broken
                                verdict = True
                                excluded.add(target.id)
                                queue.cancel(ticket)
                                ticket = None
                                retries += 1
                                yield Backoff(0, retries, f"HTTP 404 on {target.upstream.name}, failing over")
                                break
                        if status in OVERFLOW_STATUS and requested_size(adm.body):
                            # an answer size the provider refuses, naming the most it gives: noted, and the request
                            # goes again at once on this slot asking for that much (each time less: it ends)
                            try:
                                content = await response.aread()
                            except httpx.HTTPError:
                                content = b""
                            finally:
                                await response.aclose()
                            most, message = output_limit_of(status, content)
                            if most is not None and (lowered := lowered_output(adm.body, most)) is not None:
                                adm.body, asked = lowered
                                await learn_output(target, model, most, message)
                                adm.rlog.fields["error"] = (
                                    f"{target.upstream.name} gives at most {most} output tokens: asked for {asked}, "
                                    f"sent again with {most}"
                                )
                                continue
                            response = Replay(response, content, complete=True)
                        if status not in FAILURE_STATUS:
                            circuits.success(target.id)
                            verdict = True
                            yield Got(response, target)
                            return
                        reason, headers = f"HTTP {status}", response.headers
                        try:  # keep what the provider said (small), for the Requests page
                            content = await response.aread()
                        except httpx.HTTPError:
                            content = b""
                        finally:
                            await response.aclose()  # all of it is read (or the read was stopped): Replay has it
                        note_error(adm.rlog, status, content, target)
                        response = Replay(response, content, complete=True)
                        if adm.rlog.fields["fast"]:  # its fast mode failed, not the provider: no retries, and
                            circuits.success(target.id)  # the model as it is goes next (chained)
                            verdict = True
                            yield Got(response, target)
                            return

                    circuits.failure(target.id, reason)
                    verdict = True
                    others = [
                        c
                        for c in adm.candidates
                        if c.upstream_id != target.id and c.upstream_id not in excluded and available(c.upstream_id)
                    ]
                    # Failing over is the client's (or the global) retry budget's to allow; this upstream's own
                    # retry limit is about asking it again.
                    failover = bool(others) and can_retry(adm, retries)
                    if not failover and not can_retry(adm, retries, target):
                        if response is not None:
                            yield Got(response, target)  # pass the upstream's error through
                        else:
                            yield Failed(502, f"upstream unreachable: {reason}")
                        return
                    if response is not None:
                        await response.aclose()
                    retries += 1
                    if failover:  # keeping our place in the queue
                        excluded.add(target.id)
                        queue.cancel(ticket)
                        ticket = None
                        yield Backoff(0, retries, f"{reason} on {target.upstream.name}, failing over")
                        break
                    delay = retry_delay(retries - 1, headers, cfg().retry_base_delay_s, cfg().retry_max_delay_s)
                    # the slot is free while we wait (others on this pool go meanwhile); then we queue again in
                    # our place, and an upstream taken out of rotation meanwhile isn't asked again until it's back
                    queue.cancel(ticket)
                    ticket = None
                    yield Backoff(delay, retries, reason)
                    break
        finally:
            adm.rlog.fields["retries"] = retries
            if ticket is not None:
                if ticket.target is not None and not verdict and ticket.trial:
                    circuits.abandon(ticket.target.upstream_id)  # only the half-open trial this request was
                queue.cancel(ticket)

    def note_error(rlog: RequestLog, status: int, content: bytes, target: Target) -> None:
        """The provider's own error text on the request's log (Requests page), e.g. "HTTP 503 from arliai:
        model overloaded". More specific notes already there (a 429's quota message, the original wording
        of a "too long" error) are kept."""
        current = rlog.fields["error"] or ""
        if current.startswith(("too long for", "429 from")):
            return
        message = " ".join((error_message(content) or "").split()) or "(no error text)"
        rlog.fields["error"] = f"HTTP {status} from {target.upstream.name}: {message}"[:500]

    async def learn_output(target: Target, model: str, most: int, message: str) -> None:
        """The most a provider says ``model`` answers (refusing a bigger answer size): kept, so opencode is told it
        and answer sizes asked for later are lowered to it before they're sent."""
        key = (target.id, model)
        if not model or context_sizes.learned_output.get(key) == most:
            return
        context_sizes.learned_output[key] = most
        await asyncio.to_thread(store.learn_model_output, target.id, model, most, message)
        log.info(
            json.dumps({"event": "output_learned", "upstream": target.upstream.name, "model": model, "output": most})
        )

    async def check_overflow(adm: Admission, event: Got, model: str) -> tuple[Got, bool]:
        """A provider's "prompt too long" error: remember the limit it states (so the next request is
        checked before sending and opencode is told), and answer in the standard form agents act on."""
        response = event.response
        if response.status_code not in OVERFLOW_STATUS:
            return event, False
        content = await response.aread()
        overflow, limit, message = overflow_of(response.status_code, content)
        if not overflow:
            return Got(Replay(response, content, complete=True), event.target), False
        upstream = event.target.upstream
        adm.rlog.fields["error"] = f"too long for {model} on {upstream.name}: {message}"[:500]
        # only a limit this request could have hit is learned: providers repeat parts of a request in their errors,
        # so a short request "saying" a small limit mustn't shrink the model for every client
        estimate = adm.rlog.fields.get("estimate")
        plausible = isinstance(estimate, int | float) and limit and estimate * stats.ratio(model) >= limit / 2
        if plausible and model and context_sizes.learned.get((upstream.id, model)) != limit:
            context_sizes.learned[(upstream.id, model)] = limit
            await asyncio.to_thread(store.learn_model_limit, upstream.id, model, limit, message)
            log.info(
                json.dumps({"event": "context_learned", "upstream": upstream.name, "model": model, "context": limit})
            )
        known = limit or context_sizes.known(model, upstream.id)
        replay = Replay(response, overflow_body(model, known, detail=message), complete=True)
        replay.status_code = 400
        replay.headers = httpx.Headers({"content-type": "application/json"})
        return Got(replay, event.target), True

    async def chained(adm: Admission) -> AsyncIterator:
        """``attempts`` over the alias's fallback chain: on a trigger (unavailable / errors /
        refused) the request moves on to the next model, unchanged otherwise. Same events as
        ``attempts`` plus ``FellBack``; responses may be ``Replay`` wrappers (already inspected)."""
        steps = adm.steps or (Step(adm.rlog.fields["model"] or "", adm.candidates, adm.body),)
        triggers = adm.triggers
        for index, step in enumerate(steps):
            last = index == len(steps) - 1 and adm.hop is None  # a forward after it: not the last
            nxt = steps[index + 1].model if index + 1 < len(steps) else adm.hop.alias if adm.hop else None

            def fall(reason: str, step=step, nxt=nxt):
                add_note(adm.rlog, "fallback", f"{step.model} -> {nxt} ({reason})")
                return FellBack(step.model, nxt, reason)

            if (
                not last
                and "unavailable" in triggers
                and not any(
                    available(c.upstream_id) and not quota_blocked(c.upstream_id, step.model) for c in step.candidates
                )
            ):
                yield fall("unavailable")
                continue
            if index:
                adm.rlog.fields["target_model"] = step.model
                adm.rlog.fields["compaction"] = step.compaction
                adm.rlog.fields["estimate"] = step.estimate
            step_adm = dataclasses.replace(adm, candidates=step.candidates, body=step.body, fast=step.fast)
            held = None  # a response read here before it's handed on: closed if we're cancelled meanwhile
            try:
                async with contextlib.aclosing(attempts(step_adm)) as events:
                    moved_on = False
                    async for event in events:
                        held = event.response if isinstance(event, Got) else None
                        if isinstance(event, Got):
                            event, overflow = await check_overflow(adm, event, step.model)
                            held = event.response
                            if overflow and not last and "context" in triggers:
                                held = None
                                await event.response.aclose()
                                yield fall("context (provider)")
                                moved_on = True
                                break
                        if step.fast and not last and isinstance(event, Got | Failed):
                            status = event.status if isinstance(event, Failed) else event.response.status_code
                            if status != 200:  # refused fast (or it failed): the same model as it is, whatever
                                if isinstance(event, Got):  # the alias's triggers (they're for its fallbacks)
                                    held = None
                                    await event.response.aclose()
                                yield fall(f"fast mode refused: HTTP {status}")
                                moved_on = True
                                break
                        if last or not isinstance(event, Got | Failed):
                            held = None
                            yield event
                            if isinstance(event, Got | Failed) or event is None:
                                return
                            continue
                        if isinstance(event, Failed):
                            quota_out = event.kind == "upstream_quota_exhausted" and triggers & {
                                "unavailable",
                                "errors",
                            }
                            if quota_out or (event.status >= 500 and "errors" in triggers):
                                yield fall(event.message)
                                moved_on = True
                                break
                            yield event
                            return
                        response = event.response
                        status = response.status_code
                        if status >= 500 and "errors" in triggers:
                            held = None
                            await response.aclose()
                            yield fall(f"HTTP {status}")
                            moved_on = True
                            break
                        if status == 200 and adm.check is not None:  # held back whole, then checked
                            result: tuple = (None, "")
                            checks = check_answer(adm, step, event, events, triggers)
                            async with contextlib.aclosing(checks) as items:
                                async for item in items:
                                    if isinstance(item, Checking):
                                        yield item
                                    else:
                                        result = item
                            held = None  # passed on, or closed by check_answer
                            passed, why = result
                            if passed is not None:
                                yield passed
                                return
                            yield fall(why)
                            moved_on = True
                            break
                        if "refused" in triggers:
                            if 400 <= status < 500:
                                content = await response.aread()
                                if is_policy_error(status, content):
                                    held = None
                                    await response.aclose()
                                    yield fall(f"refused (HTTP {status})")
                                    moved_on = True
                                    break
                                held = None
                                yield Got(Replay(response, content, complete=True), event.target)
                                return
                            if status == 200:
                                if adm.rlog.fields["stream"]:
                                    refused, replay = await sniff_stream(response)
                                else:
                                    content = await response.aread()
                                    refused = is_refusal(answer_of(content))
                                    replay = Replay(response, content, complete=True)
                                held = None
                                if refused:
                                    await replay.aclose()
                                    yield fall("refused")
                                    moved_on = True
                                    break
                                yield Got(replay, event.target)
                                return
                        held = None
                        yield event
                        return
            except BaseException:
                if held is not None:
                    await held.aclose()
                raise
            if not moved_on:
                return
        if adm.hop is not None:  # every model of its own moved on: the alias after them takes the request
            yield Forward(adm.hop)

    async def check_answer(
        adm: Admission, step: Step, got: Got, events: AsyncIterator, triggers: frozenset[str]
    ) -> AsyncIterator[Checking | tuple[Got | None, str]]:
        """An alias's answer check: its rules (app/answer_rules.py), the built-in refusal phrases, then its taggers
        (app/taggers.py). The answer is held back while it comes, whole, or only its start when that's all its rules
        read (the rest then streams on). Yields ``Checking`` while waiting, then (the ``Got`` to pass on, "") or
        (None, why it failed: the next model's turn). An answer of a type it doesn't read (one that calls tools,
        unless ticked), or that still runs when the key's time is up, is passed on at once, unchecked. Once all of it
        is read, ``events`` (the attempt) is closed so its slot is free meanwhile, for the taggers' requests too."""
        check = adm.check
        stream = bool(adm.rlog.fields["stream"])
        timed = UsageSniffer() if stream else None  # the answer's real times, as it comes (the app sees it later)
        held = None
        try:
            reads = hold_answer(
                got.response,
                stream,
                keepalive_s(),
                adm.deadline,
                (lambda chunk: timed.feed(chunk, time.monotonic())) if timed else None,
                tools=any(k in check.kinds for k in answer_rules.TOOL_KINDS),
                start=None if check.whole else answer_rules.START_CHARS,
            )
            async with contextlib.aclosing(reads) as items:
                async for item in items:
                    if item is None:
                        yield Checking()
                    else:
                        held = item
        except httpx.HTTPError as exc:  # broke off before any of it was passed on: the next model can still answer
            await got.response.aclose()
            if "errors" not in triggers:
                raise
            yield None, f"answer broke off: {type(exc).__name__}"
            return
        replay = held.replay
        replay.sniffer = timed
        answer = held.answer
        kind = answer.kind
        if kind not in check.kinds:  # e.g. it calls tools, not ticked: passed on as it comes
            yield Got(replay, got.target), ""
            return
        if check.whole and not held.whole:
            add_note(adm.rlog, "answer_check", f"{step.model}: not checked (no time left)")
            yield Got(replay, got.target), ""
            return
        if held.whole:
            await events.aclose()  # all of it is read: the slot is free
        answered = time.monotonic()
        try:
            shown = answer.shown()
            decision = answer_rules.decide(check.rules, shown)
            rule, watched = decision.rule, decision.watched
            for r in ([rule] if rule is not None else []) + decision.tagged:
                count, _ = rule_hits.get(r.id, (0, 0.0))
                rule_hits[r.id] = (count + 1, time.time())  # for the Rules page
            given = list(dict.fromkeys(r.tag for r in decision.tagged if r.tag in check.tags))
            got_tags(adm.rlog, check, given)
            if rule is not None and rule.action == "fail":
                add_note(adm.rlog, "answer_check", f"{step.model}: rule '{rule.name}' failed it")
                spot_check(adm, check, step, shown, kind, given, rule, watched)
                note_discarded(
                    adm, step, held, timed, answered, "failed answer rule", f"rule: {rule.name}", names_of(check, given)
                )
                await replay.aclose()
                yield None, f"rule: {rule.name}"
                return
            if rule is not None and rule.action == "pass":  # nothing else runs
                add_note(adm.rlog, "answer_check", f"{step.model}: rule '{rule.name}' passed it")
                spot_check(adm, check, step, shown, kind, given, rule, watched)
                yield Got(replay, got.target), ""
                return
            if "refused" in triggers and is_refusal(answer):
                note_discarded(adm, step, held, timed, answered, "refused", None, names_of(check, given))
                await replay.aclose()
                yield None, "refused"
                return
            if rule is not None and rule.action == "pass_free":  # the free checks ran: not the taggers
                add_note(adm.rlog, "answer_check", f"{step.model}: rule '{rule.name}' passed it (free checks ran)")
                spot_check(adm, check, step, shown, kind, given, rule, watched)
                yield Got(replay, got.target), ""
                return
            asked = rule if rule is not None and rule.action == "ask" else None
            if not check.chain or (check.when == "asked" and asked is None):
                if check.chain:  # they read only answers a rule sends to them
                    add_note(adm.rlog, "answer_check", f"{step.model}: no rule asked the taggers, passed on")
                    spot_check(adm, check, step, shown, kind, given, None, watched)
                yield Got(replay, got.target), ""
                return
            if asked is not None:
                add_note(adm.rlog, "answer_check", f"{step.model}: rule '{asked.name}' asked the taggers")
            adm.rlog.fields["stage"] = "checking"
            result = taggers_mod.Tagged("pass", given)
            tagging = run_taggers(
                check,
                step.body,
                shown,
                kind,
                given,
                LANE_NAMES[adm.lane],
                adm.headers,
                adm.request_id,
                adm.deadline,
                adm.rlog,
                step.model,
            )
            async with contextlib.aclosing(tagging) as items:
                async for item in items:
                    if isinstance(item, Checking):
                        yield item
                    else:
                        result = item
            if result.judged and result.asked:  # what rules watching (and one that asked) are measured by, and learned
                learn_from(check, shown, result.outcome == "fail", result.reason, asked, watched)
            if result.outcome == "fail":
                failed = f"failed: {result.reason}"
                note_discarded(
                    adm, step, held, timed, answered, "failed answer check", failed, names_of(check, result.given)
                )
                await replay.aclose()
                yield None, f"check: {result.reason}"
                return
        except BaseException:
            await replay.aclose()
            raise
        finally:
            adm.rlog.fields["stage"] = None
        yield Got(replay, got.target), ""

    def names_of(check: Check, ids: Iterable[int]) -> list[str]:
        return taggers_mod.names(ids, check.tags)

    def got_tags(rlog: RequestLog | None, check: Check, ids: list[int]) -> None:
        """Tags an answer got: on its request (Requests page), and counted (Taggers page)."""
        if rlog is None or not ids:
            return
        add_tags(rlog, names_of(check, ids))
        now = time.time()
        for tag in ids:
            count, _ = tag_hits.get(tag, (0, 0.0))
            tag_hits[tag] = (count + 1, now)

    async def run_taggers(
        check: Check,
        body: bytes,
        shown: str,
        kind: str,
        given: list[int],
        lane: str,
        origin: Mapping[str, str] | None,
        parent: str,
        deadline: float | None,
        rlog: RequestLog | None,
        label: str,
    ) -> AsyncIterator[Checking | taggers_mod.Tagged]:
        """An alias's taggers on an answer, in its chain's order, each deciding with the tags so far (``given``: its
        rules' first): yields ``Checking`` while one runs, then the ``Tagged``. With ``rlog`` it's the answer's own
        check: what each tagger said goes on the Requests page (``label``: the model that answered) and the tags on
        the request; without, a spot check (nothing is noted, their requests are "spot check" calls)."""

        def note(text: str) -> None:
            if rlog is not None:
                add_note(rlog, "answer_check", f"{label}: {text}")

        tags, given = check.tags, list(given)
        place = {link.tagger.id: n for n, link in enumerate(check.chain)}
        index, asked, judged = 0, 0, True
        while index < len(check.chain):
            link = check.chain[index]
            tagger = link.tagger
            if kind not in tagger.reads:
                index += 1
                continue
            limit = taggers_mod.TIMEOUT_S
            if deadline is not None:
                limit = min(limit, deadline - time.monotonic())
            if limit < 1:
                note("not checked (no time left), passed on")
                yield taggers_mod.Tagged("pass", given, "no time left", False, asked)
                return
            if rlog is not None:
                yield Checking(f"checking the answer of {label}: {tagger.name}")
            payload = taggers_mod.payload(link.model, tagger, tags, body, shown, kind)
            task = asyncio.ensure_future(
                internal_completion(
                    check.client,
                    payload,
                    lane,
                    tag="check",
                    origin=origin,
                    role=f"{'tagger' if rlog is not None else 'spot check'}: {tagger.name}"[:80],
                    parent=parent,
                )
            )
            started = time.monotonic()
            late = False
            try:
                while not task.done() and (left := started + limit - time.monotonic()) > 0:
                    await asyncio.wait({task}, timeout=min(keepalive_s(), left))
                    if not task.done():
                        yield Checking()
            finally:
                if not task.done():
                    late = True
                    task.cancel()  # its own request ends too (its slot freed), as a cancelled one
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task
            asked += 1
            seconds = f"{time.monotonic() - started:.1f} s"
            # A request stopped for being late doesn't always end as cancelled: it can end with an error of its own
            # instead. That is the tagger's failure, never the answer's: raised from here it would count as the
            # model's and send the request on to the next one.
            if late or task.cancelled():
                reply = taggers_mod.Reply(None, problem=f"it took over {round(limit)} s")
            elif (error := task.exception()) is not None:
                log.warning(json.dumps({"event": "tagger_error", "tagger": tagger.name, "error": repr(error)[:200]}))
                reply = taggers_mod.Reply(None, problem="its request failed")
            elif (replied := task.result()) is None:
                reply = taggers_mod.Reply(None, problem="its request failed")
            else:
                reply = taggers_mod.reply_of(replied, tagger, tags)
            if reply.tags is None:
                judged = False
                do, to, line = link.step.no_reply, None, None
                why = f"{tagger.name} gave no tags ({reply.problem})"
                said = f"{why} ({seconds})"
                if rlog is not None:
                    log.warning(json.dumps({"event": "tagger_failed", "tagger": tagger.name, "reason": reply.problem}))
            else:
                fresh = [t for t in reply.tags if t not in given]
                given += fresh
                got_tags(rlog, check, fresh)
                do, to, line = taggers_mod.move(link.step, given)
                named = ", ".join(taggers_mod.names(reply.tags, tags)) or "nothing"
                reason = f": {reply.reason}" if reply.reason else ""
                why = f"{tagger.name} {taggers_mod.line_words(line, tags)}" if line else f"{tagger.name} tagged {named}"
                why += reason
                ignored = f" (not its tags: {', '.join(reply.ignored)})" if reply.ignored else ""
                said = f"{tagger.name} tagged {named} ({seconds}){reason}{ignored}"
            if do == "goto" and place.get(to, -1) > index:
                index, then = place[to], f"on to {check.chain[place[to]].tagger.name}"
            else:
                index += 1
                then = {"pass": "passed", "fail": "failed"}.get(do, "next")
            note(f"{said} → {then}")
            if do in ("pass", "fail"):
                yield taggers_mod.Tagged(do, given, why, judged, asked)
                return
        kind_label = answer_rules.ANSWER_KIND_LABELS.get(kind, kind)
        note("passed (no tagger failed it)" if asked else f"no tagger reads {kind_label}, passed on")
        yield taggers_mod.Tagged("pass", given, "", judged, asked)

    def learn_from(
        check: Check, shown: str, failed: bool, reason: str, rule: answer_rules.Rule | None, watched: list
    ) -> None:
        """The taggers' decision on an answer: whether it agreed with ``rule`` (the one that decided it, or asked)
        and with each rule ``watched`` (they decide nothing yet), counted for the Rules page and for rules turning on
        or off by themselves; and, when the alias's rule maker is on, the answer kept for it (app/rule_maker.py)."""
        for r in (*watched, *([rule] if rule is not None else [])):
            rule_outcomes.append((r.id, answer_rules.agrees(r.action, failed)))
        if check.learn != "off" and check.alias_id is not None:
            kept = answer_check.clip(shown, rule_maker_mod.SAMPLE_CHARS)
            answer_samples.append((check.alias_id, "fail" if failed else "pass", "" if not failed else reason, kept))
            learning_clients[check.alias_id] = check.client

    def spot_check(
        adm: Admission,
        check: Check,
        step: Step,
        shown: str,
        kind: str,
        given: list[int],
        rule: answer_rules.Rule | None,
        watched: list,
    ) -> None:
        """Some of the answers decided without the taggers (``check.spot`` %) go to them too, in the background, as
        low priority: how often the rule that decided agrees with what they decide shows on the Rules page, and a
        rule the model made that starts disagreeing goes back to watching by itself. The answer itself is already on
        its way (or failed): the spot check changes nothing for it. At most SPOTS_AT_ONCE run at once per alias (more
        are skipped), each tagger for at most its time limit."""
        if not check.chain or check.spot <= 0 or random.random() * 100 >= check.spot:  # noqa: S311
            return
        if spots_running.get(check.alias_id, 0) >= SPOTS_AT_ONCE:
            return
        spots_running[check.alias_id] = spots_running.get(check.alias_id, 0) + 1

        async def run() -> None:
            result = None
            try:
                tagging = run_taggers(
                    check, step.body, shown, kind, given, "low", adm.headers, adm.request_id, None, None, ""
                )
                async with contextlib.aclosing(tagging) as items:
                    async for item in items:
                        if isinstance(item, taggers_mod.Tagged):
                            result = item
            finally:
                if (left := spots_running.get(check.alias_id, 1) - 1) > 0:
                    spots_running[check.alias_id] = left
                else:
                    spots_running.pop(check.alias_id, None)
            if result is not None and result.judged and result.asked:
                learn_from(check, shown, result.outcome == "fail", result.reason, rule, watched)

        in_background(run())

    def in_background(work: Awaitable) -> asyncio.Task:
        """A task of QueueRouter's own (a spot check, a rule maker), kept until it ends; an error is logged."""
        task = asyncio.ensure_future(work)
        background_tasks.add(task)

        def done(t: asyncio.Task) -> None:
            background_tasks.discard(t)
            if not t.cancelled() and t.exception() is not None:
                log.warning(json.dumps({"event": "background_failed", "error": repr(t.exception())[:200]}))

        task.add_done_callback(done)
        return task

    def note_discarded(
        adm: Admission,
        step: Step,
        held,
        timed: UsageSniffer | None,
        answered: float,
        role: str,
        check: str | None = None,
        tags: list[str] | None = None,
    ) -> None:
        """An answer the app never got (it failed the check, or refused): a row of its own under the request on
        the Requests page, so what it cost counts (usage, the client's limits and quotas, its run's budget), with the
        tags it got. ``answered``: when all of it had come (monotonic)."""
        main = adm.rlog
        if timed is not None:
            tokens = timed.prompt_tokens, timed.completion_tokens, timed.cached_tokens, timed.cache_write_tokens
            timings = timed.timings(main.sent_at)
        else:
            tokens, timings = usage_from_body(held.replay.prefix), {}
        prompt, completion, cached, written = tokens
        row = RequestLog(f"qr-{uuid.uuid4().hex[:12]}", main.fields["method"], main.fields["path"], main.fields["ip"])
        row.started = main.started + (time.monotonic() - answered)  # its total time ends when it had all come
        kept = ("client", "priority", "session", "model", "alias", "upstream", "stream", "position", "queue_ms")
        kept += ("retries", "tags", "run", "user_agent", "sent_user_agent", "client_headers", "headers_ms")
        row.fields.update({key: main.fields[key] for key in kept})
        row.fields.update(
            target_model=step.model,
            compaction=step.compaction,
            estimate=step.estimate,
            role=role,
            parent=main.fields["id"],
            answer_check=check,
            answer_tags=",".join(tags or ()) or None,
        )
        granted = _granted_at(main)
        row.finish(
            stats,
            outcome="done",
            status=200,
            upstream_ms=round((answered - granted) * 1000) if granted else None,
            prompt_tokens=prompt,
            completion_tokens=completion,
            cached_tokens=cached,
            cache_write_tokens=written,
            finish_reason=held.finish,
            **timings,
        )
        used = (prompt or 0) + (completion or 0)
        limiter.record_tokens(adm.client, used)
        if adm.run is not None:
            runs.note_tokens(adm.run, used)

    # -- routes ----------------------------------------------------------------------------

    @app.get("/", include_in_schema=False)
    async def root():
        return RedirectResponse("/admin", status_code=303)

    def public_base(request: Request) -> str:
        """The externally visible base URL (PUBLIC_URL, else what the reverse proxy says)."""
        if bootstrap.public_url:
            return bootstrap.public_url
        scheme, host = request.url.scheme, request.headers.get("host", request.url.netloc)
        peer = request.client.host if request.client else ""
        if ip_in(peer, bootstrap.trusted_proxies):
            scheme = request.headers.get("x-forwarded-proto", scheme).split(",")[0].strip()
            host = request.headers.get("x-forwarded-host", host).split(",")[0].strip()
        return f"{scheme}://{host}"

    async def opencode_models(client: ClientKey, with_thinking: bool = False) -> dict[str, dict]:
        """Every model and alias ``client`` may use, with opencode limits (plan caps applied). ``with_thinking``:
        each model's thinking levels and price too (for the plugin: opencode's level selector and its session cost)."""
        targets = [t for t in snapshot.upstreams.values() if t.usable]
        if stale := [t for t in targets if catalogs.stale(t.id, cfg().models_cache_s) or catalogs.loading(t.id)]:
            await asyncio.gather(*(refresh_catalog(t) for t in stale))  # a first list on its way too, or it's missing
        served: dict[str, list[tuple[Target, dict]]] = {}  # model -> the upstreams offering it, with its entry
        listed: dict[str, list[tuple[Target, dict]]] = {}  # the same with hidden models (aliases may use them)
        for target in targets:
            for model in catalogs.models(target.id, raw=True):
                listed.setdefault(model["id"], []).append((target, model))
                if catalogs.offered(target.id, model["id"]):
                    served.setdefault(model["id"], []).append((target, model))

        def limits_on(model_id: str, on: list[Target]) -> dict[str, int] | None:
            """The smallest known context / output across the upstreams the request may go to."""
            entries = {t.id: e for t, e in listed.get(model_id, [])}
            known = [
                lim
                for t in on
                if t.id in entries and (lim := model_limits(sized(model_id, t, entries[t.id]), [t.pool.context_cap]))
            ]
            if not known:
                return None
            context = min(lim["context"] for lim in known)
            return {"context": context, "output": min(min(lim["output"] for lim in known), context)}

        def size_of(name: str, on: list[Target]) -> dict[str, int] | None:
            """A model's or an alias's limits (an alias: its target, on its pinned upstreams)."""
            bare, ids = first_model(name)  # an alias: its first model, through the aliases in it
            return limits_on(bare, [t for t in on if not ids or t.id in ids]) if bare else None

        offered_by = {m: [t.upstream.name for t, _ in pairs] for m, pairs in listed.items()}  # shown in opencode
        manual_thinking = await asyncio.to_thread(store.list_model_thinking) if with_thinking else {}
        show_prices, rank = cfg().opencode_price, cfg().opencode_rank
        priced = with_thinking or show_prices or rank  # equal scores go cheapest first
        overrides = await asyncio.to_thread(store.list_model_prices) if priced else {}  # current
        mix = await current_mix() if show_prices or rank else DEFAULT_MIX
        shown: dict[str, str] = {}  # the price in each entry's name
        allowed = client.policy.allowed_models
        result: dict[str, dict] = {}
        public: dict[str, str] = {}  # "model@upstream" -> the ID apps know it by
        for model_id in sorted(served):
            for target, entry in served[model_id]:  # one entry per provider: you choose which serves it
                key = f"{model_id}@{target.upstream.name}"
                public[key] = app_id(model_id, target.upstream.name)
                if not model_allowed(allowed, model_id, target.upstream.name, public[key]):
                    continue
                pair = [(target, entry)]
                limits = limits_on(model_id, [target])
                name = snapshot.names.listed(model_id, [target.upstream.name])
                result[key] = {"name": name, **({"limit": limits} if limits else {})}
                price = model_price(model_id, pair, overrides)
                if show_prices:
                    shown[key] = price_text(price, mix)
                if with_thinking and (levels := thinking_for(model_id, pair, manual_thinking)):
                    result[key]["thinking"] = {"variants": levels.variants, "default": levels.default}
                if with_thinking and price:
                    result[key]["cost"] = price_json(price)
                if with_thinking and reads_images(model_id, pair):
                    result[key]["input"] = ["text", "image"]
        for alias in sorted(snapshot.aliases.values(), key=lambda a: a.name):
            if allowed and alias.name not in allowed:  # by its own name: the model it sends to doesn't bring it
                continue
            target, ids = first_model(alias.name)  # "model@upstream" pins it like the upstream ticks
            pinned = [t for t in targets if not ids or t.id in ids]
            limits = limits_on(target, pinned) if target else None
            if alias.council != "off":  # every member and the judge must take the conversation: the smallest counts
                names = [alias.target_model, alias.council_judge or alias.target_model, *alias.council_members]
                sizes = [s for s in (size_of(n, targets) for n in names) if s]
                if sizes:
                    context = min(s["context"] for s in sizes)
                    limits = {"context": context, "output": min(min(s["output"] for s in sizes), context)}
            if alias.virtual_context:  # told a bigger context than the model has; compaction makes it fit
                output = limits["output"] if limits else DEFAULT_OUTPUT
                limits = {"context": alias.virtual_context, "output": min(output, alias.virtual_context)}
            on = providers(
                [t.upstream.name for t in pinned if t.upstream.name in offered_by.get(target, [])]
                or [t.upstream.name for t in pinned]
            )  # where it's sent, not what to
            result[alias.name] = {  # shown by its display name, if it has one; apps send its name (the key)
                "name": f"{alias.shown}{SEPARATOR}{on}" if on else alias.shown,
                **({"limit": limits} if limits else {}),
            }
            plain = alias.council == "off"  # a council's members and judge are asked as they are
            pairs = [(t, e) for t, e in listed.get(target, []) if t in pinned]
            if with_thinking and plain and (levels := thinking_for(target, pairs, manual_thinking)):
                result[alias.name]["thinking"] = {"variants": levels.variants, "default": levels.default}
            # a council makes several calls opencode never sees: no price rather than a low one
            price = model_price(target, pairs, overrides) if plain else None
            if show_prices and plain:
                shown[alias.name] = price_text(price, mix)
            if with_thinking and price:
                result[alias.name]["cost"] = price_json(price)
            if with_thinking and reads_images(target, pairs):
                result[alias.name]["input"] = ["text", "image"]
        order, why = [(name, "") for name in result], {}
        if rank:
            # opencode's desktop app sorts by name, so the order travels in the names; its terminal keeps this order
            scored = await asyncio.to_thread(store.list_model_scores)
            order, why = strength_order(list(result), scored, order_costs(result, overrides, mix))
        return {
            public.get(name, name): {
                **result[name],
                "name": ranking.label(
                    prefix, why.get(name, {}).get("score"), shown.get(name, ""), result[name]["name"]
                ),
            }
            for name, prefix in order
        }

    def reads_images(model: str, pairs: list) -> bool:
        """Whether opencode may send a model images: an upstream's own list says so, else the reference list by
        name. Unknown: no (opencode then refuses images for it, rather than the provider failing on them)."""
        said = [thinking_mod.takes_images(e) for _, e in pairs]
        if True in said:
            return True
        if False in said:
            return False
        return bool(reference.images(snapshot.names.name(model, pairs[0][0].upstream.name) if pairs else model))

    def text_only(model: str, target: Target, entry: dict | None) -> bool:
        """Whether a model is known to read text only on this upstream (its list, else the reference list by name).
        Unknown isn't text only: the provider decides."""
        said = thinking_mod.takes_images(entry)
        if said is None:
            said = reference.images(snapshot.names.name(model, target.upstream.name))
        return said is False

    def text_only_fit(payload: dict) -> dict:
        """``payload`` with its images replaced by a note when its model doesn't read them (judged as for
        opencode): council members and judges get the conversation the app sent for the alias."""
        stripped = council_mod.without_images(payload)
        model = payload.get("model")
        if stripped is payload or not isinstance(model, str):  # no images
            return payload
        name, only = first_model(model)
        pairs = [
            (t, e)
            for t in snapshot.upstreams.values()
            if t.usable and (not only or t.id in only)
            for e in catalogs.models(t.id, raw=True)
            if e["id"] == name
        ]
        return payload if reads_images(name or "", pairs) else stripped

    def price_json(price: Price) -> dict:
        """USD per million tokens, for the plugin (opencode works out the session cost from it)."""
        return {
            "input": round(price.input, 6),
            "output": round(price.output, 6),
            "cache_read": round(price.cached_input, 6),
        }

    @app.get("/v1/opencode-config")
    async def opencode_config(request: Request):
        """opencode provider config with this client's models (see app/opencode.py)."""
        client, denied = authenticate(request)
        if denied:
            return denied
        # keys in the order built (strongest first with ranking on): the terminal UI shows them in that order
        plugin = request.query_params.get("plugin") == "2"  # the opencode 2.x plugin also reads thinking levels
        body = json.dumps(provider_config(public_base(request), await opencode_models(client, plugin))).encode()
        # An ETag lets the opencode plugin check for new models and aliases cheaply (304 when unchanged).
        etag = '"' + hashlib.sha256(body).hexdigest()[:20] + '"'
        headers = {"ETag": etag}
        if cfg().opencode_plugin_updates:  # the plugin replaces itself when this differs from its own
            headers[PLUGIN_HEADER] = plugin_fingerprint()
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers=headers)
        return Response(body, media_type="application/json", headers={**headers, "Cache-Control": "no-cache"})

    @app.get("/.well-known/opencode")
    async def wellknown_posix(request: Request):
        return wellknown_manifest(public_base(request), "posix")

    @app.get("/windows/.well-known/opencode")
    async def wellknown_windows(request: Request):
        return wellknown_manifest(public_base(request), "windows")

    @app.get(PLUGIN_PATH)
    async def opencode_plugin(request: Request):
        """The opencode plugin (session tags, priorities, model list); holds no secrets."""
        return Response(plugin_source(public_base(request)), media_type="text/javascript; charset=utf-8")

    @app.get("/metrics")
    async def prometheus(request: Request):
        """Prometheus metrics; needs the metrics token from Settings (404 while none is set)."""
        token = cfg().metrics_token
        presented = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not token:
            return error_response("not found", 404, "not_found")
        ip = client_ip(request, bootstrap.trusted_proxies)
        user_agent = request.headers.get("user-agent", "")
        if guard.is_blocked(ip):
            guard.refused(ip, user_agent)
            return error_response("too many failed attempts", 429, "blocked")
        if not hmac.compare_digest(presented.encode(), token.encode()):
            guard.fail(ip, user_agent)
            return error_response("invalid metrics token", 401, "invalid_api_key")
        jobs_now = await asyncio.to_thread(store.jobs_by_status)
        return Response(
            metrics.render(stats, live_state(), jobs_now, __version__), media_type="text/plain; version=0.0.4"
        )

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.get("/stats")
    async def get_stats(request: Request):
        _, denied = authenticate(request)
        if denied:
            return denied
        return {"version": __version__, **live_state()}

    def month_view(client: ClientKey) -> dict:
        used, p = monthly.used(client.name), client.policy
        return {
            "month": monthly.month,
            "requests": used.requests,
            "tokens": used.tokens,
            "cost_usd": round(used.cost, 4),
            "quota": {"requests": p.month_requests, "tokens": p.month_tokens, "cost_usd": p.month_cost_usd},
        }

    @app.get("/v1/queue")
    async def get_queue(request: Request):
        """Queue hints for orchestrators deciding how many requests to send at once."""
        client, denied = authenticate(request)
        if denied:
            return denied
        state = queue_state()
        mine = state["clients"].get(client.name, {"queued": 0, "active": 0})
        position = queue.predict_position(client.name, LANES[client.priority], None)
        return {
            "active": state["active"],
            "queued": state["queued"],
            "max_concurrency": state["max_concurrency"],
            "queued_by_lane": state["queued_by_lane"],
            "client": {"name": client.name, "priority": client.priority, **mine},
            "estimated_wait_ms": estimate_wait_ms(position),
            "month": month_view(client),
        }

    async def model_entries(client: ClientKey, facts: dict[str, tuple] | None = None) -> list[dict] | JSONResponse:
        """Every offered model on every usable upstream (lists cached; doesn't use a slot), under its ID for apps,
        plus the aliases, limited to the client's allowed models. A model with a custom name gets QueueRouter's own
        entry, so nothing of the provider's shows; the others keep the provider's. Each says what it costs
        (``pricing``, OpenRouter's form, app/costs.py): the price opencode is told. In opencode's order, for apps that
        keep the list's: strongest first, equal scores cheapest first, then by name; aliases without a score last.
        ``facts`` is filled with what /model/info says beyond an entry, by ID: (price, what it makes)."""
        targets = [t for t in snapshot.upstreams.values() if t.usable]
        if stale := [t for t in targets if catalogs.stale(t.id, cfg().models_cache_s) or catalogs.loading(t.id)]:
            await asyncio.gather(*(refresh_catalog(t) for t in stale))  # a first list on its way too, or it's missing
        ids = app_ids()
        allowed = set(client.policy.allowed_models or ())
        manual_thinking = await asyncio.to_thread(store.list_model_thinking)
        overrides = await asyncio.to_thread(store.list_model_prices)
        facts = {} if facts is None else facts

        def costing(entry: dict, price: Price | None, real: str | None, raw: dict | None) -> dict:
            """``entry`` with its price, noted with what the model makes for /model/info (``raw``: the provider's
            own entry for the model ``real``)."""
            made = (media_mod.kind(real, raw) or media_mod.audio_kind(real)) if real else None
            facts[entry["id"]] = (price, made)
            if price is None:
                return entry
            own = entry.get("pricing") if isinstance(entry.get("pricing"), dict) else {}
            return {**entry, "pricing": {**own, **costs_mod.pricing(price)}}  # the provider's other prices stay

        merged: dict[str, dict] = {}
        inner: dict[str, str] = {}  # "model@upstream" or an alias's name -> the ID in the list
        everything: dict[str, dict] = {}  # hidden models too: an alias may point at one
        offering: dict[str, list[tuple[Target, dict]]] = {}  # each model's upstreams, hidden too (aliases' levels)
        for target in targets:
            upstream = target.upstream.name
            for model in catalogs.models(target.id, raw=True):
                real = model["id"]
                entry = sized(real, target, model)
                everything.setdefault(real, entry)
                offering.setdefault(real, []).append((target, model))
                public = ids.of.get((upstream, real))
                if public is None or not model_allowed(allowed, real, upstream, public):
                    continue  # hidden there, or not this client's
                pair = [(target, model)]
                levels = thinking_for(real, pair, manual_thinking)
                if (target.id, real) in snapshot.names.custom:
                    named = own_entry(public, entry, levels, reads_images(real, pair))
                    shown = media_mod.marked(thinks(named, levels), real)
                else:
                    shown = media_mod.marked(thinks({**entry, "id": public}, levels), real)  # images: oh-my-pi
                merged[public] = costing(shown, price_on(real, target, model, overrides), real, model)
                inner[f"{real}@{upstream}"] = public
        if not merged and all(catalogs.ids(t.id) is None for t in targets):
            return error_response("no upstream returned a model list", 502, "upstream_error")
        for alias in snapshot.aliases.values():
            if not allowed or alias.name in allowed:
                bare, pins = first_model(alias.name)
                pairs = [(t, e) for t, e in offering.get(bare or "", []) if not pins or t.id in pins]
                plain = alias.council == "off"  # a council's members and judge are asked as they are
                levels = thinking_for(bare, pairs, manual_thinking) if plain and bare and pairs else None
                # a council makes several calls: no price rather than a low one (as for opencode)
                price = model_price(bare, pairs, overrides) if plain and bare and pairs else None
                shown = thinks(alias_entry(alias, everything.get(bare or "")), levels)
                merged[alias.name] = costing(shown, price, bare, pairs[0][1] if pairs else None)
                inner[alias.name] = alias.name
        scored = await asyncio.to_thread(store.list_model_scores)
        order, why = strength_order(list(inner), scored, order_costs(inner, overrides, await current_mix()))
        listed = [merged[inner[name]] for name, _ in order if why[name]["source"] != "alias"]
        return listed + [merged[name] for name, _ in order if why[name]["source"] == "alias"]  # no score: last

    @app.get("/v1/models")
    async def models(request: Request):
        client, denied = authenticate(request)
        if denied:
            return denied
        if unavailable := not_configured():
            return unavailable
        data = await model_entries(client)
        return data if isinstance(data, Response) else {"object": "list", "data": data}

    @app.get("/v1/models/{model_id:path}")
    async def model_info(model_id: str, request: Request):
        """One model ("retrieve model" in the SDKs), answered from the same list; "model@upstream" names
        the model on that upstream."""
        client, denied = authenticate(request)
        if denied:
            return denied
        if unavailable := not_configured():
            return unavailable
        data = await model_entries(client)
        if isinstance(data, Response):
            return data
        bare, pin = split_pin(model_id)
        found = next((m for m in data if m["id"] == model_id), None)
        allowed = client.policy.allowed_models  # a bare name an alias has is the alias's, as in model_allowed
        lets_in = not allowed or model_id in allowed or (bare in allowed and bare not in snapshot.aliases)
        if found is None and pin and lets_in:
            found = next(({**m, "id": model_id} for m in catalogs.models(pin[0]) if m["id"] == bare), None)
        if found is None:
            return error_response(f"The model '{model_id}' does not exist", 404, "model_not_found")
        return found

    @app.get("/model/info")
    @app.get("/v1/model/info")
    async def litellm_model_info(request: Request):
        """The model list as LiteLLM's proxy gives it (app/costs.py), for apps that read prices and sizes there and
        nowhere else: oh-my-pi (``discovery.type: litellm``), Roo Code's LiteLLM provider, Crush (``type: litellm``).
        The same models as /v1/models for this key, under the IDs apps send."""
        client, denied = authenticate(request)
        if denied:
            return denied
        if unavailable := not_configured():
            return unavailable
        facts: dict[str, tuple] = {}
        data = await model_entries(client, facts)
        if isinstance(data, Response):
            return data
        rows = []
        for entry in data:
            price, made = facts.get(entry["id"], (None, None))
            sizes = model_limits(entry, ())  # its output is a default when none is known: only a known one is said
            context = sizes["context"] if sizes else None
            rows.append(costs_mod.model_info(entry, price, context, listed_output(entry), made))
        return {"data": rows}

    @app.get("/v1/audio/voices")
    async def audio_voices(request: Request):
        """The voices a speech model can speak with (app/voices.py; QueueRouter's own path: OpenAI's API has none).
        ``model``: one of this key's speech models (default: the first); ``language``, ``gender``, ``search`` and
        ``group`` narrow the list, ``limit`` cuts it."""
        client, denied = authenticate(request)
        if denied:
            return denied
        if unavailable := not_configured():
            return unavailable
        made = await media_models(client)
        if isinstance(made, Response):
            return made
        speakers = {public: real for public, kind, real in made if kind == "speech"}
        model = request.query_params.get("model") or next(iter(speakers), "")
        if model not in speakers:
            return error_response(f"'{model}' isn't a speech model this key can use", 404, "model_not_found")
        found = voices_fitting(speakers[model], request.query_params)
        if found is None:
            return error_response(f"no list of voices is known for '{model}'", 404, "voices_unknown")
        fit, total = found
        limit = request.query_params.get("limit") or ""
        shown = fit[: int(limit)] if limit.isdigit() and int(limit) > 0 else fit
        return {
            "object": "list",
            "model": model,
            "data": shown,
            "matched": len(fit),
            "total": total,
            "source": voices_mod.SOURCE,
            "read_at": round(voices.fetched_at),
        }

    # -- video jobs (app/media.py): started by POST /v1/videos through the normal pipeline, followed here ---------

    @app.get("/v1/videos/models")
    async def video_models(request: Request):
        """The models that make videos, as OpenRouter lists them (``/videos/models``)."""
        client, denied = authenticate(request)
        if denied:
            return denied
        if unavailable := not_configured():
            return unavailable
        data = await model_entries(client)
        if isinstance(data, Response):
            return data
        return {"object": "list", "data": [m for m in data if m.get("output_modalities") == ["video"]]}

    async def video_task(job) -> tuple[Target | None, dict, Response | None]:
        """A job's provider and Qwen's latest word on its task, or the error to answer instead."""
        target = snapshot.upstreams.get(job["upstream_id"])
        if target is None:
            return None, {}, error_response("the provider of this video was removed", 410, "provider_removed")
        url = f"{media_mod.api_root(target.upstream.base_url)}/{media_mod.TASKS}/{job['task_id']}"
        headers = {"Authorization": f"Bearer {target.api_key}", "Accept": "application/json"}
        try:
            response = await app.state.client.get(url, headers=headers, timeout=60)
        except httpx.HTTPError as exc:
            return target, {}, error_response(f"upstream error: {type(exc).__name__}", 502, "upstream_error")
        if response.status_code != 200:
            answer = media_mod.error_answer(response, response.content)
            return target, {}, Response(answer.content, answer.status_code, media_type="application/json")
        return target, media_mod.task_of(response.content), None

    def video_made(request: Request, client: ClientKey, job, target: Target, cost: float | None, task: dict) -> None:
        """A finished video on the Requests and Usage pages, priced once (the job was settled just now), with its
        seconds and resolution."""
        seconds, units = media_mod.video_units(task)
        ip = client_ip(request, bootstrap.trusted_proxies)
        rlog = RequestLog(f"qr-{uuid.uuid4().hex[:12]}", "GET", f"/v1/videos/{job['id']}", ip)
        rlog.fields.update(
            client=client.name,
            model=job["alias"] or job["model"],
            target_model=job["model"],
            upstream=target.upstream.name,
            media_cost=cost,
            video_seconds=seconds,
            media_units=units,
            user_agent=(request.headers.get("user-agent") or "")[:300] or None,
        )
        rlog.finish(stats, outcome="done", status=200)

    async def video_progress(job_id: str, request: Request, client: ClientKey) -> dict | Response:
        """How a video job is going: {"job": OpenRouter's form, "task": Qwen's word, "row": the job}, or the error to
        answer instead. The first time it's seen done it's priced and recorded, and QueueRouter keeps a copy."""
        job = await asyncio.to_thread(store.media_job, job_id, client.name)
        if job is None:
            return error_response(f"video job '{job_id}' not found", 404, "not_found")
        target, task, failed = await video_task(job)
        if failed is not None:
            return failed
        output = task.get("output") if isinstance(task.get("output"), dict) else {}
        status = media_mod.STATUSES.get(str(output.get("task_status")), "in_progress")
        cost = job["cost"]
        if status == "completed":
            cost = media_mod.task_cost(job["model"], task, bool(job["audio"]))
            if await asyncio.to_thread(store.settle_media_job, job_id, status, cost):
                video_made(request, client, job, target, cost, task)
            if (
                isinstance(link := output.get("video_url"), str)
                and await asyncio.to_thread(store.media_file, job_id) is None
            ):
                keep_media(
                    job_id, client.name, "video", url=link, provider_until=job["created"] + media_mod.PROVIDER_KEEPS_S
                )
        elif status in media_mod.FINISHED:
            await asyncio.to_thread(store.settle_media_job, job_id, status, None)  # nothing made: nothing to pay
        elif status != job["status"]:
            await asyncio.to_thread(store.mark_media_job, job_id, status)
        error = output.get("message") if status in ("failed", "expired") else None
        answer = media_mod.job(job_id, status, public_base(request), cost, str(error) if error else None)
        return {"job": answer, "task": task, "row": job}

    @app.get("/v1/videos/{job_id}")
    async def video_status(job_id: str, request: Request):
        """How a video job is going (OpenRouter's form); once done, where the video is and what it cost."""
        client, denied = authenticate(request)
        if denied:
            return denied
        progress = await video_progress(job_id, request, client)
        return progress if isinstance(progress, Response) else progress["job"]

    @app.get("/v1/videos/{job_id}/content")
    async def video_content(job_id: str, request: Request):
        """The finished video itself: QueueRouter's copy once it has one, else passed on from the provider's
        temporary link (a day)."""
        client, denied = authenticate(request)
        if denied:
            return denied
        job = await asyncio.to_thread(store.media_job, job_id, client.name)
        if job is None:
            return error_response(f"video job '{job_id}' not found", 404, "not_found")
        if (kept := await asyncio.to_thread(store.media_file, job_id)) is not None and kept["file"]:
            path = os.path.join(media_dir, kept["file"])
            if await asyncio.to_thread(os.path.exists, path):
                return FileResponse(path, media_type=kept["mime"] or "video/mp4")
        _, task, failed = await video_task(job)
        if failed is not None:
            return failed
        output = task.get("output") if isinstance(task.get("output"), dict) else {}
        link = output.get("video_url")
        if output.get("task_status") != "SUCCEEDED" or not isinstance(link, str):
            return error_response("the video isn't ready", 409, "not_ready")
        if urllib.parse.urlsplit(link).scheme not in ("http", "https"):
            return error_response("the provider gave no usable link", 502, "upstream_error")
        try:
            response = await app.state.client.send(app.state.client.build_request("GET", link), stream=True)
        except httpx.HTTPError as exc:
            return error_response(f"upstream error: {type(exc).__name__}", 502, "upstream_error")
        if response.status_code != 200:
            await response.aclose()
            return error_response(f"the video's link answered {response.status_code}", 502, "upstream_error")
        kept = {k: v for k, v in response.headers.items() if k.lower() == "content-length"}
        return StreamingResponse(
            response.aiter_raw(),
            media_type=response.headers.get("content-type", "video/mp4"),
            headers=kept,
            background=BackgroundTask(response.aclose),
        )

    # -- made images and videos behind download links (/media/<token>) -------------------------------------
    # One link per image or video: a redirect to the provider's own file while it lasts (Qwen keeps it a day), else
    # QueueRouter's copy in <data>/media, kept media_keep_days and up to media_max_mb. The token is the file's id,
    # encrypted with QueueRouter's key: it names nothing else, and no key goes in a link.

    media_dir = os.path.join(bootstrap.data_dir, "media")
    media_tasks: set[asyncio.Task] = set()  # copies being fetched (kept here so they aren't collected)

    def media_link(request: Request, file_id: str) -> str:
        return f"{public_base(request)}/media/{store.fernet.encrypt(file_id.encode()).decode()}"

    async def save_media(file_id: str, mime: str, data: bytes | None = None, url: str | None = None) -> None:
        """A copy of an image or video: its bytes, or what its link gives (up to media_max_mb)."""
        name = f"{file_id}{media_mod.EXTENSIONS.get(mime.split(';')[0].strip(), '.bin')}"
        path, limit = os.path.join(media_dir, name), cfg().media_max_mb * 1024 * 1024
        try:
            os.makedirs(media_dir, exist_ok=True)
            if data is None:
                async with app.state.client.stream("GET", url or "", timeout=300) as response:
                    if response.status_code != 200:
                        raise httpx.HTTPError(f"HTTP {response.status_code}")
                    mime = response.headers.get("content-type", mime).split(";")[0].strip() or mime
                    got = bytearray()
                    async for chunk in response.aiter_bytes():
                        got += chunk
                        if len(got) > limit:
                            raise httpx.HTTPError("bigger than media_max_mb")
                size = len(got)
                await asyncio.to_thread(Path(path).write_bytes, bytes(got))
            else:
                size = len(data)
                await asyncio.to_thread(Path(path).write_bytes, data)
            await asyncio.to_thread(store.keep_media_file, file_id, name, mime, size)
        except (httpx.HTTPError, OSError) as exc:
            with contextlib.suppress(OSError):
                os.remove(path)
            log.warning(json.dumps({"event": "media_copy_failed", "id": file_id, "error": repr(exc)[:200]}))

    def keep_media(
        file_id: str,
        client: str,
        kind: str,
        data: bytes | None = None,
        mime: str | None = None,
        url: str | None = None,
        provider_until: float | None = None,
    ) -> None:
        """Note a made image or video under ``file_id`` and keep a copy of it in the background."""
        row = {"id": file_id, "client": client, "kind": kind, "provider_url": url, "provider_until": provider_until}
        store.add_media_file(row)
        default = "video/mp4" if kind == "video" else "image/png"
        task = asyncio.create_task(save_media(file_id, mime or default, data, url))
        media_tasks.add(task)
        task.add_done_callback(media_tasks.discard)

    def prune_media() -> None:
        """Copies older than media_keep_days, then the oldest over media_max_mb (in the daily maintenance)."""
        stale = store.stale_media_files(cfg().media_keep_days, cfg().media_max_mb * 1024 * 1024)
        for row in stale:
            if row["file"]:
                with contextlib.suppress(OSError):
                    os.remove(os.path.join(media_dir, row["file"]))
        store.drop_media_files([row["id"] for row in stale])

    @app.get("/media/{token}")
    async def media_download(token: str):
        """A made image or video: the provider's file while it has it, else QueueRouter's copy."""
        try:
            ttl = int((cfg().media_keep_days + 1) * 86_400)
            file_id = store.fernet.decrypt(token.encode(), ttl=ttl).decode()
        except (InvalidToken, ValueError):
            return error_response("this link is unknown or has expired", 404, "not_found")
        row = await asyncio.to_thread(store.media_file, file_id)
        if row is not None and row["provider_url"] and time.time() < (row["provider_until"] or 0):
            return RedirectResponse(row["provider_url"], 302)
        path = os.path.join(media_dir, row["file"]) if row is not None and row["file"] else ""
        if path and await asyncio.to_thread(os.path.exists, path):
            return FileResponse(path, media_type=row["mime"] or "application/octet-stream")
        return error_response("this image or video is no longer kept", 410, "gone")

    # -- /mcp/media: QueueRouter's own MCP server for images and videos (app/mcp.py) ---------------------------

    async def serve_as(request: Request, client: ClientKey, path: str, body: dict) -> tuple[int, bytes, Mapping]:
        """A /v1 request made by a tool, through the normal pipeline as ``client`` (queue, limits, Requests page),
        from the app's address and with its User-Agent."""
        scope = {
            "type": "http",
            "method": "POST",
            "path": f"/v1/{path}",
            "raw_path": f"/v1/{path}".encode(),
            "query_string": b"",
            "headers": [],
            "client": (client_ip(request, bootstrap.trusted_proxies), 0),
            "server": None,
            "scheme": "http",
            "root_path": "",
            "http_version": "1.1",
        }
        headers = {"content-type": "application/json", "user-agent": request.headers.get("user-agent", "")}
        response = await serve(Request(scope, _never_disconnects), client, path, json.dumps(body).encode(), headers, "")
        if isinstance(response, StreamingResponse):
            chunks = [c if isinstance(c, bytes) else c.encode() async for c in response.body_iterator]
            return response.status_code, b"".join(chunks), response.headers
        return response.status_code, bytes(response.body), response.headers

    def failure(status: int, content: bytes) -> str:
        try:
            message = json.loads(content)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            message = content[:300].decode("utf-8", "replace") or "no error text"
        return f"failed ({status}): {message}"

    async def media_models(client: ClientKey) -> list[tuple[str, str, str]] | Response:
        """(id for apps, "image" / "video", the real ID) of the models ``client`` may use that make them."""
        data = await model_entries(client)
        if isinstance(data, Response):
            return data
        ids = app_ids()
        made = []
        for entry in data:
            kind = (
                (entry.get("output_modalities") or [None])[0]
                if len(entry.get("output_modalities") or []) == 1
                else None
            )
            real = ids.to.get(entry["id"], (entry["id"], ""))[0]
            kind = kind if kind in ("image", "video") else media_mod.audio_kind(real)  # speech, transcription
            if kind is not None:
                made.append((entry["id"], kind, real))
        return made

    async def mcp_tool(request: Request, client: ClientKey, name: str, args: dict) -> dict:
        made = await media_models(client)
        if isinstance(made, Response):
            return mcp_mod.text(f"The model list isn't available: {failure(made.status_code, bytes(made.body))}", True)
        if name == "list_media_models":
            if not made:
                return mcp_mod.text("This key can use no image, video or speech models.")
            lines = [f"- {public} ({kind}): {media_mod.price_text(real, kind)}" for public, kind, real in made]
            return mcp_mod.text("Models this key can use:\n" + "\n".join(lines))
        if name == "check_video":
            return await mcp_check_video(request, client, str(args.get("job_id") or ""))
        if name == "list_voices":
            model = args.get("model") or next((public for public, k, _ in made if k == "speech"), None)
            if not isinstance(model, str) or not model:
                return mcp_mod.text("This key can use no speech model.", True)
            real = next((r for public, _, r in made if public == model), model)
            return mcp_mod.text(voices_said(model, real, args))
        kind = {"generate_image": "image", "generate_video": "video", "text_to_speech": "speech"}.get(
            name, "transcription"
        )
        model = args.get("model") or next((public for public, k, _ in made if k == kind), None)
        if not isinstance(model, str) or not model:
            return mcp_mod.text(f"This key can use no {kind} model.", True)
        real = next((r for public, _, r in made if public == model), model)
        if kind == "speech":
            return await mcp_speech(request, client, model, args)
        if kind == "transcription":
            return await mcp_transcribe(request, client, model, args)
        prompt = args.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return mcp_mod.text("A prompt is required.", True)
        if kind == "image":
            return await mcp_image(request, client, model, real, prompt, args)
        return await mcp_video(request, client, model, real, prompt, args)

    def links(value) -> list[str]:
        return [v for v in (value if isinstance(value, list) else [value]) if isinstance(v, str) and v.strip()]

    def voices_fitting(real: str, args: Mapping) -> tuple[list[dict], int] | None:
        """(the voices of the model ``real`` that fit ``args``: language, gender, search, group; how many it has),
        None when no voices are known for it (app/voices.py)."""
        known = voices.of(real)
        if known is None:
            return None
        wanted = {k: str(args[k]) for k in ("language", "gender", "search", "group") if isinstance(args.get(k), str)}
        return voices_mod.matching(known, **wanted), len(known)

    def voices_said(model: str, real: str, args: Mapping) -> str:
        """list_voices' answer: a line per voice, its id first."""
        found = voices_fitting(real, args)
        if found is None:
            have = ", ".join(sorted(voices.models)) or "none"
            return (
                f"No list of voices is known for {model} (lists are known for: {have}). "
                "Without a voice, text_to_speech uses the model's default."
            )
        fit, total = found
        limit = args.get("limit")
        limit = limit if isinstance(limit, int) and not isinstance(limit, bool) else 40
        shown = fit[: max(1, min(limit, 200))]
        groups: dict[str, int] = {}
        for voice in fit:
            groups[voice.get("group", "")] = groups.get(voice.get("group", ""), 0) + 1
        said = [f"{len(fit)} of {model}'s {total} voices fit; {len(shown)} shown."]
        said[0] += " Set voice to the id before the colon."
        if len(shown) < len(fit):
            said.append("Narrow the list with language, gender, search or group, or raise limit (up to 200).")
        if len(groups) > 1:
            said.append("Groups: " + ", ".join(f"{name} ({count})" for name, count in groups.items() if name) + ".")
        said.extend(f"- {voices_mod.line(voice)}" for voice in shown)
        read = time.strftime("%Y-%m-%d", time.gmtime(voices.fetched_at))
        said.append(f"From Qwen's voice page ({voices_mod.SOURCE}), read {read}.")
        return "\n".join(said)

    def spent(headers: Mapping) -> str:
        """ ", $0.0012" from what a translated answer said it cost (media.UNIT_HEADERS), else nothing."""
        cost = media_mod.units_of(headers)["media_cost"]
        return ", $" + f"{cost:.6f}".rstrip("0").rstrip(".") if cost is not None else ""

    async def mcp_speech(request: Request, client: ClientKey, model: str, args: dict) -> dict:
        text = args.get("text")
        if not isinstance(text, str) or not text.strip():
            return mcp_mod.text("The text to speak is required.", True)
        body: dict = {"model": model, "input": text, "response_format": args.get("format") or "mp3"}
        if isinstance(args.get("voice"), str) and args["voice"].strip():
            body["voice"] = args["voice"]
        status, content, headers = await serve_as(request, client, media_mod.SPEECH_PATH, body)
        if status >= 400:
            hint = " A voice must be one of the model's own: see list_voices." if "voice" in body else ""
            return mcp_mod.text(f"Text to speech {failure(status, content)}.{hint}", True)
        mime = (headers.get("content-type") or "audio/mpeg").split(";")[0].strip()
        file_id = f"speech-{uuid.uuid4().hex}"
        keep_media(file_id, client.name, "audio", data=content, mime=mime)
        blocks = [{"type": "audio", "data": base64.b64encode(content).decode(), "mimeType": mime}]
        blocks = blocks if len(content) <= mcp_mod.INLINE_BYTES else []
        said = f"Spoke {len(text):,} characters with {model}{spent(headers)}. Download: {media_link(request, file_id)}"
        return {"content": [*blocks, {"type": "text", "text": said}], "isError": False}

    async def mcp_transcribe(request: Request, client: ClientKey, model: str, args: dict) -> dict:
        audio = args.get("audio")
        if not isinstance(audio, str) or not audio.strip():
            return mcp_mod.text("The audio (an https link or a data: URL) is required.", True)
        body: dict = {"model": model, "file": audio, "response_format": "json"}
        for field in ("language", "format", "prompt"):
            if isinstance(args.get(field), str) and args[field].strip():
                body[field] = args[field]
        status, content, headers = await serve_as(request, client, media_mod.TRANSCRIBE_PATH, body)
        if status >= 400:
            return mcp_mod.text(f"The transcription {failure(status, content)}", True)
        units = media_mod.units_of(headers)
        heard = f"{units['audio_seconds']:g} s of audio" if units["audio_seconds"] is not None else "the audio"
        try:
            text = json.loads(content)["text"]
        except (ValueError, KeyError, TypeError):
            text = content.decode("utf-8", "replace")
        return mcp_mod.text(f"Transcribed {heard} with {model}{spent(headers)}:\n\n{text}")

    async def mcp_image(request: Request, client: ClientKey, model: str, real: str, prompt: str, args: dict) -> dict:
        inputs = links(args.get("input_images"))
        body: dict = {"model": model, "prompt": prompt, "n": args.get("n") or 1, "response_format": "b64_json"}
        for field in ("size", "negative_prompt", "seed"):
            if args.get(field) is not None:
                body[field] = args[field]
        if inputs:
            body["input_references"] = [{"type": "image_url", "url": url} for url in inputs]
        status, content, _ = await serve_as(request, client, "images/edits" if inputs else "images/generations", body)
        if status >= 400:
            return mcp_mod.text(f"The image {failure(status, content)}", True)
        answer = json.loads(content)
        blocks, urls = [], []
        for item in answer.get("data") or []:
            file_id = f"image-{uuid.uuid4().hex}"
            if isinstance(item.get("b64_json"), str):
                raw, mime = base64.b64decode(item["b64_json"]), item.get("media_type") or "image/png"
                keep_media(file_id, client.name, "image", data=raw, mime=mime)
                if len(raw) <= mcp_mod.INLINE_BYTES:  # the app shows it; a bigger one only by its link
                    blocks.append({"type": "image", "data": item["b64_json"], "mimeType": mime})
            elif isinstance(item.get("url"), str):
                keep_media(
                    file_id,
                    client.name,
                    "image",
                    url=item["url"],
                    provider_until=time.time() + media_mod.PROVIDER_KEEPS_S,
                )
            else:
                continue
            urls.append(media_link(request, file_id))
        usage = answer.get("usage") or {}
        made = f"{len(urls)} image{'s' if len(urls) != 1 else ''}" + (
            f" ({usage['size']})" if usage.get("size") else ""
        )
        cost = f", ${usage['cost']:.3f}" if isinstance(usage.get("cost"), int | float) else ""
        note = "" if len(blocks) == len(urls) else " (too big to show here: open the link)"
        summary = f"Made {made} with {model}{cost}. Download{note}:\n" + "\n".join(urls)
        return {"content": [*blocks, {"type": "text", "text": summary}], "isError": False}

    async def mcp_video(request: Request, client: ClientKey, model: str, real: str, prompt: str, args: dict) -> dict:
        seconds = args.get("duration") if isinstance(args.get("duration"), int) else 5
        resolution = args.get("resolution") if isinstance(args.get("resolution"), str) else "720p"
        body: dict = {"model": model, "prompt": prompt, "duration": seconds, "resolution": resolution}
        for field in ("aspect_ratio", "seed"):
            if args.get(field) is not None:
                body[field] = args[field]
        frames = [
            {"type": "image_url", "image_url": {"url": url[0]}, "frame_type": role}
            for role in ("first_frame", "last_frame")
            if (url := links(args.get(role)))
        ]
        if frames:
            body["frame_images"] = frames
        kinds = (("reference_images", "image_url"), ("reference_videos", "video_url"), ("audio", "audio_url"))
        references = [{"type": kind, kind: {"url": url}} for field, kind in kinds for url in links(args.get(field))]
        if references:
            body["input_references"] = references
        if args.get("sound") is False:
            body["generate_audio"] = False
        if served_on_qwen(model):  # Qwen takes media as links: inline ones become QueueRouter's
            body = await host_inline(request, client, body)
        status, content, _ = await serve_as(request, client, "videos", body)
        if status >= 400:
            return mcp_mod.text(f"The video {failure(status, content)}", True)
        job_id = json.loads(content).get("id")
        estimate = media_mod.video_cost(real, seconds, resolution) if seconds > 0 else None
        about = f", about ${estimate:.2f}" if estimate is not None else ""
        length = "a video of the length it picks" if seconds == -1 else f"a {seconds} s video"
        return mcp_mod.text(
            f"Started {length} at {resolution} with {model}{about}. job_id: {job_id}\n"
            "It takes one to three minutes: call check_video with this job_id in about 30 seconds."
        )

    async def host_inline(request: Request, client: ClientKey, payload: dict) -> dict:
        """A video request with its data: URLs (inline images, videos, sound) replaced by QueueRouter's own links,
        which Qwen can fetch: its video API takes media as public links. Kept like made media (media_keep_days)."""
        found: dict[str, str] = {}
        for _, url in media_mod.inline_media(payload):
            if url in found or (decoded := media_mod.decode_data_url(url)) is None:
                continue
            data, mime = decoded
            file_id = f"input-{uuid.uuid4().hex}"
            await asyncio.to_thread(store.add_media_file, {"id": file_id, "client": client.name, "kind": "input"})
            await save_media(file_id, mime, data)  # written before the request goes: Qwen fetches it next
            found[url] = media_link(request, file_id)
        return media_mod.replace_media(payload, found) if found else payload

    async def mcp_check_video(request: Request, client: ClientKey, job_id: str) -> dict:
        progress = await video_progress(job_id, request, client)
        if isinstance(progress, Response):
            return mcp_mod.text(f"Can't check {job_id}: {failure(progress.status_code, bytes(progress.body))}", True)
        job, row = progress["job"], progress["row"]
        status = job["status"]
        if status == "completed":
            _, units = media_mod.video_units(progress["task"])
            cost = job.get("usage", {}).get("cost")
            spent = f", ${cost:.3f}" if isinstance(cost, int | float) else ""
            return mcp_mod.text(
                f"Completed: {units or 'the video'} with {row['model']}{spent}.\n"
                f"Download: {media_link(request, job_id)}"
            )
        if status in media_mod.FINISHED:
            return mcp_mod.text(f"The video {status}: {job.get('error') or 'no reason given'}. It costs nothing.", True)
        waited = round(time.time() - row["created"])
        return mcp_mod.text(f"Still {status.replace('_', ' ')} after {waited} s. Check again in about 20 seconds.")

    async def mcp_media(request: Request, key: str | None) -> Response:
        client, denied = authenticate(request, key)
        if denied:
            return denied
        try:
            message = json.loads(await request.body())
        except ValueError:
            return JSONResponse(mcp_mod.error(None, mcp_mod.PARSE_ERROR, "the body isn't JSON"), status_code=400)
        answer = await mcp_mod.handle(message, lambda name, args: mcp_tool(request, client, name, args), __version__)
        return Response(status_code=202) if answer is None else JSONResponse(answer)

    @app.post("/mcp/media")
    async def mcp_media_header(request: Request):
        """For apps that send the client key as a header (Claude Code, oh-my-pi, opencode...)."""
        return await mcp_media(request, None)

    @app.post("/mcp/media/{key}")
    async def mcp_media_keyed(key: str, request: Request):
        """For apps whose connector takes only an address (the Claude app): the client key in it."""
        return await mcp_media(request, key)

    @app.get("/mcp/media")
    @app.get("/mcp/media/{key}")
    async def mcp_media_get():
        """No stream of the server's own (MCP's streamable HTTP without it): POST only."""
        return Response(status_code=405, headers={"Allow": "POST"})

    async def _never_disconnects() -> dict:
        await asyncio.Event().wait()
        return {"type": "http.disconnect"}

    async def execute_job(row, request_body: dict) -> tuple[int, bytes]:
        """Run a stored job through the normal pipeline (non-streaming), as its client."""
        client = next((c for c in snapshot.clients.values() if c.name == row["client"]), None)
        if client is None:
            body = error_body("the client of this job no longer exists or is disabled", 403, "client_unavailable")
            return 403, json.dumps(body).encode()
        path = row["endpoint"].removeprefix("/v1/")
        scope = {
            "type": "http",
            "method": "POST",
            "path": row["endpoint"],
            "raw_path": row["endpoint"].encode(),
            "query_string": b"",
            "headers": [],
            "client": ("job", 0),
            "server": None,
            "scheme": "http",
            "root_path": "",
            "http_version": "1.1",
        }
        tags = ",".join(["job", *[t for t in (row["tags"] or "").split(",") if t]])
        headers = {
            "content-type": "application/json",
            "x-queuerouter-priority": row["priority"],
            "x-queuerouter-tags": tags,
        }
        response = await serve(
            Request(scope, _never_disconnects), client, path, json.dumps(request_body).encode(), headers, ""
        )
        if isinstance(response, StreamingResponse):  # shouldn't happen (stream is removed); read it all
            chunks = [c if isinstance(c, bytes) else c.encode() async for c in response.body_iterator]
            return response.status_code, b"".join(chunks)
        return response.status_code, bytes(response.body)

    job_runner = jobs_mod.JobRunner(store, execute_job, lambda: app.state.client, usage_from_body)

    # -- compaction: summarise mode (see app/compaction.py) ---------------------------------

    async def internal_completion(
        client: ClientKey,
        payload: dict,
        priority: str,
        tag: str = "compaction",
        origin: Mapping[str, str] | None = None,
        role: str | None = None,
        parent: str | None = None,
    ) -> bytes | None:
        """A chat completion through the normal pipeline (queue, limits, Requests page) as ``client``;
        the answer's body, or None if it failed. ``origin``: the headers of the request it is made for,
        so it identifies as the same app (User-Agent, session ids; never credentials), on the Requests
        page and at the provider; ``role`` and ``parent`` label it there. Images become a note for a
        model that reads text only."""
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "headers": [],
            "client": ("compaction", 0),
            "server": None,
            "scheme": "http",
            "root_path": "",
            "http_version": "1.1",
        }
        headers = {k.lower(): v for k, v in (origin or {}).items() if k.lower() not in _NOT_INHERITED}
        headers = {k: v for k, v in headers.items() if not k.startswith("x-queuerouter-")}
        headers.update(
            {"content-type": "application/json", "x-queuerouter-priority": priority, "x-queuerouter-tags": tag}
        )
        if role:
            headers["x-queuerouter-role"] = role
        if parent:
            headers["x-queuerouter-parent"] = parent
        try:
            response = await serve(
                Request(scope, _never_disconnects),
                client,
                "chat/completions",
                json.dumps(text_only_fit(payload)).encode(),
                headers,
                "",
                allow_defer=False,
                allow_council=False,
                internal=True,
            )
        except Exception as exc:  # summaries and council members are extras: never fail the user's request
            log.warning(json.dumps({"event": f"{tag}_failed", "client": client.name, "error": repr(exc)[:200]}))
            return None
        if isinstance(response, StreamingResponse) or response.status_code != 200:
            return None
        return bytes(response.body)

    search_skips: dict[str, float] = {}  # search provider -> monotonic time until which it's left out (it failed)
    search_quota: dict = {"at": 0.0, "key": "", "quota": None}  # Synthetic's hourly search quota, kept a minute

    def search_key_of(provider: str, key: str) -> str:
        """A search provider's key: the one set for it, or for Synthetic left blank, a Synthetic upstream's."""
        if key or provider != "synthetic":
            return key
        for target in snapshot.upstreams.values():
            upstream = target.upstream
            if upstream.preset == "synthetic" or "synthetic.new" in upstream.base_url.lower():
                return target.api_key
        return ""

    def search_plan() -> list[tuple[str, str, str]]:
        """The search providers to ask, in order: [(provider, key, SearXNG's address)]; none when search is off."""
        s = cfg()
        if s.search_provider in ("", "off"):
            return []
        chosen = [(s.search_provider, s.search_key), (s.search_backup, s.search_backup_key)]
        return [(p, search_key_of(p, key), s.search_url) for p, key in chosen if p not in ("", "off")]

    async def web_search(query: str, count: int) -> websearch.Found:
        """A web search by the provider set in Settings, or its backup when that one fails (app/websearch.py)."""
        found = await websearch.search_any(app.state.client, search_plan(), query, count, search_skips)
        if found.failed:
            log.info(json.dumps({"event": "search_backup_used", "provider": found.provider, "failed": found.failed}))
        return found

    async def search_status() -> str:
        """For Settings > Web search: Synthetic's searches left this hour, and a provider left out for now."""
        plan = search_plan()
        notes = []
        key = next((key for provider, key, _ in plan if provider == "synthetic"), "")
        if key:
            if search_quota["key"] != key or time.monotonic() - search_quota["at"] > 60:
                quota = await websearch.synthetic_quota(app.state.client, key)
                search_quota.update(at=time.monotonic(), key=key, quota=quota)
            if quota := search_quota["quota"]:
                left = max(quota["limit"] - quota["used"], 0)
                when = time.strftime("%H:%M UTC", time.gmtime(quota["renews_at"])) if quota["renews_at"] else ""
                notes.append(
                    f"Synthetic: {left} of {quota['limit']} searches left this hour"
                    + (f" (renews {when})." if when else ".")
                )
            else:
                notes.append("Synthetic: its search quota couldn't be read (check the key).")
        elif any(provider == "synthetic" for provider, _, _ in plan):
            notes.append("Synthetic has no key: set one here, or add a Synthetic upstream.")
        now = time.monotonic()
        for provider, _, _ in plan:
            if (until := search_skips.get(provider, 0.0)) > now and len(plan) > 1:
                minutes = max(round((until - now) / 60), 1)
                notes.append(f"{provider} failed its last search: the other provider answers for {minutes} more min.")
        return " ".join(notes)

    app.state.search_status = search_status

    async def try_tagger(client_name: str, payload: dict) -> tuple[bytes | None, str]:
        """The Taggers page's Try it: a tagger's request, as an enabled client (a row of its own on the Requests
        page); (its reply's body, "") or (None, why not)."""
        client = next((c for c in snapshot.clients.values() if c.name == client_name), None)
        if client is None:
            return None, f"there's no enabled client named {client_name}"
        with made_for(None):  # for no request: it counts under its own model
            body = await internal_completion(client, payload, "normal", tag="check", role="tagger: try it")
        return body, "" if body is not None else "its request failed (the Requests page says why)"

    app.state.try_tagger = try_tagger

    def chosen_edits(alias, client: ClientKey, done: frozenset[int]) -> list[edits_mod.Edit]:
        """The prompt edits a request gets, in order: its alias's, then its group's and its client's own (the
        client's policy has both); those already made to it (``done``: forwarded from another alias) aren't again."""
        ids = dict.fromkeys((*(alias.edits if alias else ()), *client.policy.edits))
        found = (snapshot.edits.get(i) for i in ids if i not in done)
        return [edit for edit in found if edit is not None and edit.on]

    def edit_asker(client: ClientKey, headers: Mapping[str, str], request_id: str) -> edits_mod.Ask:
        """How a request's model edits ask their model: as its client, in its lane, as a call made for it (a row
        of its own under it on the Requests page, so its cost counts)."""
        priority = LANE_NAMES[request_lane(headers, client)]

        async def ask(edit: edits_mod.Edit, messages: list[dict]) -> str | None:
            payload = {"model": edit.settings.get("model"), "messages": messages}
            role = f"prompt edit: {edit.label}"[:80]
            body = await internal_completion(
                client, payload, priority, tag="edit", origin=headers, role=role, parent=request_id
            )
            return edits_mod.reply_text(body)

        return ask

    def summariser(alias, step_model: str) -> tuple[str, int | None]:
        """The model that writes summaries (the alias's compaction model, else the step's) and its context."""
        name = alias.compact_model or step_model
        real, only = first_model(name)
        return name, model_context(real, candidates_for(real, only, raw=True)) if real else None

    def load_summary(key: str | None) -> compaction_mod.Plan | None:
        if not key:
            return None
        summaries.idle_s = cfg().compaction_idle_minutes * 60
        plan = summaries.get(key)
        if plan is None and cfg().compaction_saved and (data := store.load_summary(key)):
            plan = compaction_mod.plan_from_dict(data)
            if plan is not None:
                summaries.put(key, plan)
        return plan

    def notebook_key(client: ClientKey, headers: Mapping[str, str], payload: dict) -> str | None:
        """The orchestrator notebook of a conversation (client, session and start), like summaries."""
        session = session_key(headers, client.name, payload)
        return compaction_mod.conversation_key(client.name, session, payload.get("messages"))

    def load_notebook(key: str | None) -> str:
        if not key:
            return ""
        notebooks.idle_s = cfg().compaction_idle_minutes * 60
        text = notebooks.get(key)
        if text is None and cfg().compaction_saved and (data := store.load_summary(f"notebook:{key}")):
            text = str(data.get("notebook") or "")
            notebooks.put(key, text)
        return text or ""

    def keep_notebook(key: str | None, client: str, text: str) -> None:
        """Saved like summaries (memory, or encrypted in the database with "Save summaries" on)."""
        if not key:
            return
        notebooks.put(key, text)
        if cfg().compaction_saved:
            store.save_summary(f"notebook:{key}", client, {"notebook": text})

    def keep_summary(key: str | None, client: str, plan: compaction_mod.Plan) -> None:
        if not key:
            return
        summaries.put(key, plan)
        if cfg().compaction_saved:
            store.save_summary(key, client, compaction_mod.plan_to_dict(plan))

    async def write_summary(
        client: ClientKey,
        messages: list,
        cut_from: int,
        cut_to: int,
        previous,
        model: str,
        context: int | None,
        priority: str,
        origin: Mapping[str, str] | None = None,
    ) -> tuple[str | None, bool]:
        """(summary of messages[cut_from:cut_to], whether an earlier summary was extended). Rolling: an
        earlier summary of a shorter stretch is extended with just the newly old part, in chunks that fit
        the summarising model, one after another."""
        text, begin, extended = "", cut_from, False
        if previous is not None and previous.summary and previous.cut_from == cut_from and previous.cut_to <= cut_to:
            text, begin, extended = previous.summary, previous.cut_to, True
        budget = (context or 131_072) * 0.6 - compaction_mod.SUMMARY_TOKENS - 1_000
        size = max(int(budget * CHARS_PER_TOKEN), 8_000)
        for part in compaction_mod.chunks(messages[begin:cut_to], size):
            summary_request = compaction_mod.summary_payload(model, text, part)
            body = await internal_completion(client, summary_request, priority, "compaction", origin, "summary")
            if body is None or (text := compaction_mod.summary_text(body) or "") == "":
                return None, extended
        return text or None, extended

    async def summarise_request(
        client: ClientKey,
        session: str | None,
        payload: dict,
        context: int,
        output: int,
        alias,
        step_model: str,
        priority: str,
        start_at: float = compaction_mod.START_AT,
        background: bool = False,
        write: bool = True,
        origin: Mapping[str, str] | None = None,
    ) -> compaction_mod.Result | None:
        """Summarise mode: reuse the conversation's summary while the request stays under ``start_at`` of
        the context, else extend it (down to about half). With ``background``, a request that still fits
        under BLOCK_AT goes out at once (with the current summary, or none yet) while the summary is
        extended alongside; only a request that wouldn't fit waits for it."""
        if not compaction_mod.needed(payload, context, output, start_at):
            return None
        messages = payload["messages"]
        key = compaction_mod.conversation_key(client.name, session, messages)
        before = estimate_prompt_tokens(payload)
        if background and write and key and (lock := summary_locks.get(key)) is not None and lock.locked():
            # another request of this conversation is writing the summary: don't wait for it while this one
            # still fits under BLOCK_AT with the summary there is (or none yet)
            previous = await asyncio.to_thread(load_summary, key)
            if previous is not None and not previous.matches(messages):
                previous = None
            current = compaction_mod.with_summary(payload, previous) if previous is not None else payload
            if not compaction_mod.needed(current, context, output, compaction_mod.BLOCK_AT):
                after = estimate_prompt_tokens(current)
                return compaction_mod.Result(current, before, after, "summarise", previous is not None, "updating")
        async with summary_lock(key or ""):  # one summariser per conversation; the others wait and reuse
            previous = await asyncio.to_thread(load_summary, key)
            if previous is not None and not previous.matches(messages):
                previous = None
            current = compaction_mod.with_summary(payload, previous) if previous is not None else payload
            if previous is not None and not compaction_mod.needed(current, context, output, start_at):
                return compaction_mod.Result(current, before, estimate_prompt_tokens(current), "summarise", True)
            if not write:  # only use what exists (the deferred retry): trim takes over otherwise
                return None
            if background and key and not compaction_mod.needed(current, context, output, compaction_mod.BLOCK_AT):
                if key not in summarising:  # one background update per conversation
                    summarising.add(key)
                    asyncio.ensure_future(
                        background_summary(
                            key, client, session, payload, context, output, alias, step_model, "low", origin
                        )
                    )
                after = estimate_prompt_tokens(current)
                return compaction_mod.Result(current, before, after, "summarise", previous is not None, "updating")
            cut = compaction_mod.make_plan(payload, compaction_mod.summarise_goal(context, output), shorten_old=False)
            if cut is None or cut.cut_to <= cut.cut_from:
                return None
            model, model_ctx = summariser(alias, step_model)
            text, extended = await write_summary(
                client, messages, cut.cut_from, cut.cut_to, previous, model, model_ctx, priority, origin
            )
            if text is None:
                return None
            plan = compaction_mod.summary_plan(messages, cut.cut_from, cut.cut_to, text)
            await asyncio.to_thread(keep_summary, key, client.name, plan)
        shrunk = compaction_mod.with_summary(payload, plan)
        note = "summary updated" if extended else "new summary"
        return compaction_mod.Result(shrunk, before, estimate_prompt_tokens(shrunk), "summarise", False, note)

    # -- model council (see app/council.py) -------------------------------------------------

    def council_compacted(client: ClientKey, alias, payload: dict, request_headers) -> dict:
        """Council members and the judge get the conversation as it is, under their own model names (so no
        alias compaction of their own): with compaction on, it's trimmed first to fit the smallest context
        among the models taking part."""
        if alias.compact == "off" or not isinstance(payload.get("messages"), list):
            return payload
        contexts = []
        for named in {alias.target_model, alias.council_judge or alias.target_model, *alias.council_members}:
            model, pin = first_model(named)
            candidates = candidates_for(model, pin, raw=True) if model else ()
            if candidates and (context := model_context(model, candidates)):
                contexts.append(int(context / stats.ratio(model)))  # in estimate units, as for the alias
        if not contexts:
            return payload
        context = min(contexts)
        output = requested_output(payload) or min(DEFAULT_OUTPUT, context // 8)
        session = session_key(request_headers, client.name, payload)
        plans.idle_s = cfg().compaction_idle_minutes * 60
        # per conversation start too: a subagent sharing its parent's session id gets its own plan
        start = compaction_mod.conversation_key(client.name, session, payload["messages"])
        key = f"{start}:council:{alias.name}" if start else None
        result = compact_request(dict(payload), context, output, plans, key)
        return result.payload if result is not None else payload

    async def run_council(
        request,
        client,
        alias,
        payload,
        request_headers,
        lane,
        tags,
        path,
        body,
        query,
        original: dict | None = None,
        onward: dict | None = None,
        edit_info: tuple[str, edits_mod.Outcome | None] | None = None,
    ) -> Response:
        """Members answer at once (internal requests, tagged "council"), the judge picks one or writes the
        answer. A streaming app gets its response headers at once and keep-alives meanwhile. ``onward``: how the
        request was forwarded here from another alias (serve's ``via``, ``then``, ``parent``, ``place``);
        ``edit_info``: the request's id and what its prompt edits did (already in ``payload``)."""
        onward = onward or {}
        via = onward.get("via") or ()
        priority = LANE_NAMES[lane]
        stream = payload.get("stream") is True
        request_id, edit_outcome = edit_info or (f"qr-{uuid.uuid4().hex[:12]}", None)
        rlog = RequestLog(request_id, "POST", f"/v1/{path}", client_ip(request, bootstrap.trusted_proxies))
        if edit_outcome is not None:
            rlog.fields["edits"] = edit_outcome.summary()
            rlog.edit_detail = edit_outcome.detail
        rlog.fields.update(
            client=client.name,
            user_agent=(request_headers.get("user-agent") or "")[:300] or None,
            client_headers=client_identity(request_headers, payload),
            role=(request_headers.get("x-queuerouter-role") or "")[:80] or None,
            parent=onward.get("parent") or (request_headers.get("x-queuerouter-parent") or "")[:40] or None,
            priority=priority,
            model=via[0] if via else alias.name,
            via=" → ".join((*via, alias.name))[:300] if via else None,
            tags=",".join([*tags, "council"]),
            stream=stream,
            stage="council",
        )
        inflight[rlog.fields["id"]] = rlog  # "council…" in the Now table while members and judge work
        search_count, search_errors = [0], []  # web searches run for the members (app/websearch.py)
        notes: asyncio.Queue[str] = asyncio.Queue()  # progress, streamed to the app as reasoning (opencode: "Thought")

        timeline: list[list] = []  # [seconds, note]: the trace page
        began_at = time.monotonic()
        keep_content = client.policy.logs_content(time.time())

        def progress(note: str, private: str = "") -> None:
            """A step of the work: streamed whole to the app; on the trace page ``private`` (excerpts of the
            conversation: tasks, queries, addresses) only for clients with content logging on."""
            # excerpts of the conversation are stored encrypted, apart from the note, and only with content logging
            # on; the trace page shows them only to admins allowed to read logged content
            excerpt = store.encrypt(private[:400]) if keep_content and private else ""
            timeline.append([round(time.monotonic() - began_at, 1), note[:200], excerpt])
            if stream:
                notes.put_nowait(note + private)

        async def orchestrate(base, members, searching, fetching, member, web_tool) -> tuple[bytes | None, None]:
            """Mode "orchestrate": the orchestrator (the judge model) plans, delegates tasks to members, uses the
            web and a calculator through tools QueueRouter runs, and finally answers (text or the app's tools).
            Budgets: rounds, member tasks, time; past them it is told to finish."""
            orchestrator = alias.council_judge or alias.target_model
            roster = list(members)
            key = notebook_key(client, request_headers, original or base)  # before compaction: stays the same
            notebook = await asyncio.to_thread(load_notebook, key)
            own = [council_mod.ask_tool(roster), tools_mod.CALC_TOOL]
            own += [council_mod.NOTEBOOK_TOOL] if key else []
            own += [council_mod.ADOPT_TOOL] if base.get("tools") else []
            own += [websearch.TOOL] if searching else []
            own += [websearch.FETCH_TOOL] if fetching else []
            own_names = {t["function"]["name"] for t in own}
            today = tools_mod.today()
            roles = council_mod.parse_roles(alias.council_roles, roster)
            prompt = council_mod.orchestration_prompt(
                roster,
                alias.orch_rounds,
                alias.orch_tasks,
                searching,
                fetching,
                today,
                alias.council_instructions,
                council_mod.roster_text(roster, roles),
            )
            if key:
                prompt += council_mod.notebook_section(notebook)
            messages = council_mod.with_orchestration(base["messages"], prompt)
            first_round = len(messages)
            orch_model, orch_pin = split_pin(orchestrator)
            orch_context = model_context(orch_model, candidates_for(orch_model, orch_pin, raw=True))
            orch_context = int(orch_context / stats.ratio(orch_model)) if orch_context else None

            def fitted(messages: list) -> list:
                """Members' answers and pages pile up round after round: past 80% of the orchestrator's context the
                oldest long results are shortened (start and end kept), so a round isn't lost to an overflow."""
                if not orch_context:
                    return messages
                out = list(messages)
                for i in range(first_round, len(out)):
                    if estimate_prompt_tokens({"messages": out}) <= orch_context * 0.8:
                        break
                    content = out[i].get("content")
                    if (
                        out[i].get("role") == "tool"
                        and isinstance(content, str)
                        and len(content) > compaction_mod.LONG_OUTPUT
                    ):
                        out[i] = {**out[i], "content": compaction_mod.shorten(content)}
                return out

            deadline = time.monotonic() + alias.orch_seconds
            rounds, tasks, web_used = 0, [0], [0]
            told_to_finish = False  # a round ran past the rounds or time budget: its next answer is the last
            proposals: dict[str, dict] = {}  # P1, P2…: app tool calls members proposed
            final: list[bytes] = []  # set when it adopts proposals: the answer

            app_names = {(t.get("function") or {}).get("name") for t in base.get("tools") or [] if isinstance(t, dict)}

            def describe_answer(who: str, message: dict, sources: list[str], propose: bool) -> str:
                """A member's answer for the orchestrator; its proposed app tool calls get numbers (only calls of
                the app's own tools, and only when proposals were asked for)."""
                calls = [
                    c
                    for c in message.get("tool_calls") or []
                    if propose and (c.get("function") or {}).get("name") in app_names
                ]
                shown = {k: v for k, v in message.items() if k != "tool_calls"}
                text = council_mod.render({**shown, "_sources": sources} if sources else shown)
                if calls:
                    found = {}
                    for call in calls:
                        pid = f"P{len(proposals) + 1}"
                        proposals[pid] = found[pid] = call
                    progress(f"{who} proposes {len(found)} tool call(s): {', '.join(found)}")
                    text = f"{text}\n\n{council_mod.proposals_text(found)}".strip()
                return text

            started_from = "continues from its notebook" if notebook else "is planning"
            progress(f"Orchestrator ({orchestrator}) {started_from} · team: {', '.join(roster)}")

            async def run(call: dict, closed: bool) -> dict:
                name = (call.get("function") or {}).get("name")
                if closed and name not in (council_mod.ADOPT_NAME, council_mod.NOTEBOOK_NAME):  # wrapping up is allowed
                    text = "Budget used up: write your final answer now with what you have."
                elif name == council_mod.ASK_NAME:
                    who, task = websearch.call_argument(call, "member"), websearch.call_argument(call, "task")
                    wants_proposals = websearch.call_argument(call, "propose").lower() in ("true", "1", "yes")
                    propose = bool(base.get("tools")) and wants_proposals  # app tools exist to propose
                    if who not in roster:
                        text = f"No member called {who!r}. The team: {', '.join(roster)}."
                    elif tasks[0] >= alias.orch_tasks:
                        text = "No member tasks left in this step's budget: finish with what you have."
                    else:
                        tasks[0] += 1
                        progress(f"→ {who}", f": {' '.join(task.split())[:160]}")
                        brief = [
                            {
                                "role": "system",
                                "content": council_mod.member_prompt(
                                    searching, fetching, today, roles.get(who, ("", ""))
                                ),
                            },
                            {"role": "user", "content": task},
                        ]
                        body, sources = await member(
                            roster.index(who) + 1, who, brief, f"orchestrator member {who}", who, app_tools=propose
                        )
                        message = council_mod.message_of(body) if body else None
                        if message is None:
                            text = f"{who} didn't answer."
                        else:
                            text = describe_answer(who, message, sources, propose)
                elif name == council_mod.ADOPT_NAME:
                    arguments = websearch.call_arguments(call)
                    wanted = [str(p).strip().upper() for p in arguments.get("proposals") or [] if str(p).strip()]
                    unknown = [p for p in wanted if p not in proposals]
                    chosen = {p: proposals[p] for p in wanted if p in proposals}
                    if not chosen or unknown:
                        known = ", ".join(proposals) or "none yet"
                        text = f"Unknown proposals {unknown or wanted}: the proposals so far are {known}."
                    elif problem := council_mod.conflicts(chosen):
                        text = f"Not adopted: {problem}."
                    else:
                        progress(f"Adopting {', '.join(chosen)} for the app")
                        final.append(council_mod.adopted_body(chosen, str(arguments.get("text") or ""), orchestrator))
                        text = "Adopted: the calls go to the app."
                elif name == council_mod.NOTEBOOK_NAME:
                    text_in = websearch.call_argument(call, "text")[: council_mod.NOTEBOOK_MAX]
                    await asyncio.to_thread(keep_notebook, key, client.name, text_in)
                    progress(f"Notebook updated ({len(text_in.splitlines())} lines)")
                    text = "Notebook saved."
                elif name == tools_mod.CALC_NAME:
                    text = tools_mod.calculate(websearch.call_argument(call, "expression"))
                    progress("Calculated", f": {text}")
                elif (name == websearch.TOOL_NAME and searching) or (name == websearch.FETCH_NAME and fetching):
                    if web_used[0] >= alias.council_search_max * max(1, len(roster)):
                        text = "No web searches or page reads left in this step's budget."
                    else:
                        web_used[0] += 1
                        text = await web_tool(call, "Orchestrator")
                else:
                    text = f"Unknown tool {name!r}."
                return {"role": "tool", "tool_call_id": call.get("id", ""), "content": text}

            while True:
                asked = {
                    **base,
                    "model": orchestrator,
                    "messages": (messages := fitted(messages)),
                    "tools": [*(base.get("tools") or []), *own],
                }
                body = await internal_completion(
                    client, asked, priority, "council", request_headers, "orchestrator", rlog.fields["id"]
                )
                message = council_mod.message_of(body) if body else None
                if message is None:
                    rlog.fields["council"] = f"orchestrator ({orchestrator}) didn't answer: {alias.target_model} alone"
                    progress(f"The orchestrator didn't answer: {alias.target_model} answers alone.")
                    return None, None
                mine = [
                    c for c in message.get("tool_calls") or [] if (c.get("function") or {}).get("name") in own_names
                ]
                summary = f"orchestrate: {rounds} rounds, {tasks[0]} member tasks"
                if not mine:
                    rlog.fields["council"] = summary
                    progress("Orchestrator is answering.")
                    return body, None
                # told to finish (rounds or time used up), still delegating: keep what it says
                if rounds > alias.orch_rounds or told_to_finish:
                    rlog.fields["council"] = f"{summary} (budget)"
                    progress("Budget used up: taking the orchestrator's answer as it is.")
                    return council_mod.without_calls(body, own_names), None
                if note := " ".join(str(message.get("content") or "").split())[:300]:
                    progress("Orchestrator", f": {note}")
                rounds += 1
                closed = rounds > alias.orch_rounds or time.monotonic() > deadline
                told_to_finish = told_to_finish or closed
                results = await asyncio.gather(*(run(call, closed) for call in mine))
                if final:  # it adopted members' proposals: they are the answer
                    rlog.fields["council"] = (
                        f"orchestrate: {rounds} rounds, {tasks[0]} member tasks · adopted proposals"
                    )
                    return final[0], None
                assistant = {"role": "assistant", "content": message.get("content") or "", "tool_calls": mine}
                messages = [*messages, assistant, *results]

        async def work() -> tuple[bytes | None, Response | None]:
            base = {k: v for k, v in payload.items() if k not in ("stream", "stream_options")}
            members = alias.council_members[: council_mod.MAX_MEMBERS]
            s = cfg()
            searching = alias.council_search and s.search_provider not in ("", "off")

            fetching = alias.council_fetch
            # only the tools this alias has on: a call to the other one is the app's (or nobody's) to answer
            own_web = {*([websearch.TOOL_NAME] if searching else []), *([websearch.FETCH_NAME] if fetching else [])}

            async def web_tool(call: dict, who: str) -> str:
                """Run a web_search / web_fetch call for ``who``; the text for the model (results or why not)."""
                name = (call.get("function") or {}).get("name")
                if name == websearch.FETCH_NAME:
                    url = websearch.call_argument(call, "url")
                    progress(f"{who} reads a page", f": {url[:100]}")
                    try:
                        final, text = await websearch.fetch(app.state.client, url)
                    except websearch.SearchError as exc:
                        search_errors.append("a page couldn't be read")  # the reason can name the host
                        progress(f"{who}: couldn't read it", f" ({exc})")  # the reason can name the host
                        return f"Couldn't read {url}: {exc}. Do not present its content as known."
                    progress(f"{who}: read {len(text):,} characters")
                    return f"Page {final}:\n{text}"
                query = websearch.call_query(call)
                progress(f"{who} searches the web", f': "{query[:80]}"')
                search_count[0] += 1
                try:
                    found = await web_search(query, alias.council_search_results)
                except websearch.SearchError as exc:
                    search_errors.append(str(exc))
                    progress(f"{who}: search failed ({exc})")
                    return f"Search failed: {exc}. Do not present unverified facts as found."
                backup = f" from {found.provider} ({'; '.join(found.failed)})" if found.failed else ""
                progress(f"{who}: {len(found.results)} results{backup}")
                return websearch.results_text(query, found.results)

            async def member(
                i: int,
                model: str,
                messages: list | None = None,
                role: str | None = None,
                label: str | None = None,
                app_tools: bool = True,
            ) -> tuple[bytes | None, list[str]]:
                """One member's answer; with web tools on, its searches / page reads run here and it is asked
                again with the results, until it answers without them (or reaches the limit)."""
                role = role or f"council member {i}/{len(members)}"
                label = label or model
                began = time.monotonic()
                messages, sources, used = list(messages or base["messages"]), [], 0
                web = [*([websearch.TOOL] if searching else []), *([websearch.FETCH_TOOL] if fetching else [])]
                tools = [*((base.get("tools") or []) if app_tools else []), *web]
                while True:
                    asked = {**base, "model": model, "messages": messages}
                    asked.pop("tools", None)
                    asked.pop("tool_choice", None)
                    if tools:
                        asked["tools"] = tools
                    body = await internal_completion(
                        client, asked, priority, "council", request_headers, role, rlog.fields["id"]
                    )
                    message = council_mod.message_of(body) if body else None
                    calls = (message or {}).get("tool_calls") or []
                    wanted = [c for c in calls if (c.get("function") or {}).get("name") in own_web] if web else []
                    if not wanted:
                        seconds = round(time.monotonic() - began)
                        progress(f"✓ {label} answered ({seconds}s)" if message else f"✗ {label} didn't answer")
                        return body, sources
                    results = []
                    for call in wanted:
                        if used >= alias.council_search_max:
                            text = "Limit reached: answer now with what you have."
                        else:
                            used += 1
                            text = await web_tool(call, label)
                            if not text.startswith(("Search failed", "Couldn't read")):
                                sources.append(text)
                        results.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": text})
                    if used >= alias.council_search_max and all(
                        r["content"].startswith("Limit reached") for r in results
                    ):
                        # it keeps searching past the limit: take what it says, without those calls
                        return council_mod.without_calls(body, own_web), sources
                    assistant = {"role": "assistant", "content": message.get("content") or "", "tool_calls": wanted}
                    messages = [*messages, assistant, *results]
                    role = f"{role.split(' · ')[0]} · after search"

            if alias.council == "orchestrate":
                return await orchestrate(base, members, searching, fetching, member, web_tool)

            names = ", ".join(members)
            progress(
                f"Council ({alias.council}): asking {len(members)} member(s): {names}"
                + (" · web search on" if searching else "")
            )
            roles = council_mod.parse_roles(alias.council_roles, members)

            def briefed(m: str) -> list | None:  # a member with a role gets it in its instructions
                if m not in roles:
                    return None
                return council_mod.with_orchestration(base["messages"], council_mod.role_note(*roles[m]))

            replies = await asyncio.gather(*(member(i, m, briefed(m)) for i, m in enumerate(members, 1)))
            answered = []
            for m, (b, sources) in zip(members, replies, strict=True):
                if b and (msg := council_mod.message_of(b)):
                    shown = {**msg, "_sources": sources} if searching else dict(msg)
                    if m in roles:
                        shown["_role"] = roles[m][0]
                    answered.append((m, shown, b))
            if not answered:
                rlog.fields["council"] = f"no member answered: {alias.target_model} alone"
                progress(f"No member answered: {alias.target_model} answers alone.")
                return None, None
            if len(answered) == 1 and alias.council == "pick":  # nothing to choose between
                rlog.fields["council"] = f"only {answered[0][0]} answered"
                progress(f"Only {answered[0][0]} answered: using its answer.")
                return answered[0][2], None
            judge = alias.council_judge or alias.target_model
            candidates = [(m, msg) for m, msg, _ in answered]
            if alias.council == "pick":
                progress(f"The judge ({judge}) is choosing between {len(answered)} answers…")
                verdict = await internal_completion(
                    client,
                    council_mod.judge_payload(payload, judge, "pick", candidates, alias.council_instructions),
                    priority,
                    "council",
                    request_headers,
                    "council judge",
                    rlog.fields["id"],
                )
                said = (council_mod.message_of(verdict) or {}).get("content") if verdict else None
                chosen = council_mod.verdict(said, len(answered))
                index = chosen if chosen is not None else 0
                note = (
                    ""
                    if chosen is not None
                    else " (no verdict)"
                    if not verdict
                    else " (unclear verdict: took answer 1)"
                )
                if chosen is None and said:
                    # the reply itself only in the (encrypted, permission-gated) trace, never the plain error column
                    rlog.fields["error"] = "council judge's reply wasn't a clear number"
                    progress("The judge's reply wasn't a clear number", f": {said[:200]}")
                rlog.fields["council"] = f"pick {index + 1}/{len(answered)}: {answered[index][0]}{note}"
                progress(f"Judge chose answer {index + 1}: {answered[index][0]}{note}")
                return answered[index][2], None
            progress(f"The judge ({judge}) is writing the answer from {len(answered)} answers…")
            judged = council_mod.judge_payload(payload, judge, "combine", candidates, alias.council_instructions)
            judge_headers = {
                **request_headers,
                "x-queuerouter-tags": ",".join([*tags, "council"]),
                "x-queuerouter-role": "council judge",
                "x-queuerouter-parent": rlog.fields["id"],
            }
            response = await serve(
                request,
                client,
                path,
                json.dumps(text_only_fit(judged)).encode(),
                judge_headers,
                query,
                allow_defer=False,
                allow_council=False,
                internal=True,  # QueueRouter's own call, like the members: the key's model list allowed the alias
            )
            rlog.fields["council"] = f"combine {len(answered)}: {judge}"
            return None, response

        def finish(ok: bool) -> None:
            inflight.pop(rlog.fields["id"], None)
            rlog.fields["target_model"] = alias.target_model
            rlog.fields["timeline"] = json.dumps(timeline[-300:], ensure_ascii=False) if timeline else None
            if search_count[0]:
                rlog.fields["council"] = f"{rlog.fields['council'] or ''} · {search_count[0]} searches".lstrip(" ·")
            if search_errors and not rlog.fields["error"]:
                rlog.fields["error"] = f"web search: {search_errors[0]}"[:500]
            rlog.finish(stats, outcome="done" if ok else "error", status=200 if ok else 502)

        async def fallback() -> Response:  # no member answered: the alias's own model, as without a council
            return await serve(request, client, path, body, request_headers, query, allow_council=False, **onward)

        if not stream:
            try:  # stopped when the app goes away, as for a plain request: members free their slots
                outcome = await run_until_disconnect(request, work())
            except Exception:
                finish(False)
                raise
            if isinstance(outcome, Response):  # the app went away
                finish(False)
                return outcome
            content, response = outcome
            if content is not None:
                finish(True)
                return Response(
                    content,
                    200,
                    media_type="application/json",
                    headers={"X-QueueRouter-Council": header_value(rlog.fields["council"] or "")},
                )
            finish(response is not None)
            return response if response is not None else await fallback()

        async def events() -> AsyncIterator[bytes]:
            task = asyncio.ensure_future(work())
            ok = False
            started = time.monotonic()
            getter = None
            try:
                while not task.done() or not notes.empty():
                    if notes.empty():
                        yield b": council at work\n\n"  # keep-alive between notes
                        getter = asyncio.ensure_future(notes.get())
                        done, _ = await asyncio.wait(
                            {task, getter},
                            timeout=max(1.0, keepalive_s()),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if getter not in done:
                            getter.cancel()
                            continue
                        note = getter.result()
                    else:
                        note = notes.get_nowait()
                    yield council_mod.reasoning_chunk(note, alias.name, round(time.monotonic() - started))
                content, response = task.result()
                ok = content is not None or response is not None
            except Exception as exc:
                log.warning(json.dumps({"event": "council_failed", "error": repr(exc)[:200]}))
                content, response = None, None
            finally:
                if getter is not None and not getter.done():
                    getter.cancel()
                if not task.done():  # the app went away while members answered: stop the council
                    task.cancel()
                finish(ok)
            if content is not None:
                yield council_mod.as_stream(content, alias.target_model)
                return
            if response is None:
                response = await fallback()
            if isinstance(response, StreamingResponse):
                # closed with us: when the app goes away mid-answer, its slot is released at once
                async with contextlib.aclosing(response.body_iterator) as chunks:
                    async for chunk in chunks:
                        yield chunk if isinstance(chunk, bytes) else chunk.encode()
            elif response.status_code >= 400:
                yield b"data: " + bytes(response.body).replace(b"\n", b" ") + b"\n\n"
            else:
                yield council_mod.as_stream(bytes(response.body), alias.target_model)

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        )

    summarising: set[str] = set()  # conversations whose summary is being extended in the background

    def summary_would_block(client: ClientKey, session: str | None, payload: dict, context: int, output: int) -> bool:
        """Whether this request would have to wait for a summary to be written (see summarise_request)."""
        if not compaction_mod.needed(payload, context, output):
            return False
        messages = payload["messages"]
        key = compaction_mod.conversation_key(client.name, session, messages)
        previous = load_summary(key)
        current = payload
        if previous is not None and previous.matches(messages):
            current = compaction_mod.with_summary(payload, previous)
            if not compaction_mod.needed(current, context, output):
                return False
        return not key or compaction_mod.needed(current, context, output, compaction_mod.BLOCK_AT)

    def deferred_response(request, client, path, body, headers, query, write, model, priority) -> StreamingResponse:
        """Answer a streaming request at once and keep the connection alive (SSE comments, which apps
        ignore) while its summary is written, then serve it normally and pass its stream on. Without this
        the app sees no response headers for a minute or more, gives up and retries."""

        async def stream() -> AsyncIterator[bytes]:
            request_id = f"qr-{uuid.uuid4().hex[:12]}"
            placeholder = RequestLog(request_id, "POST", f"/v1/{path}", client_ip(request, bootstrap.trusted_proxies))
            placeholder.fields.update(
                client=client.name, model=model, priority=priority, stream=True, stage="compacting"
            )
            placeholder.fields["user_agent"] = ((headers or dict(request.headers)).get("user-agent") or "")[
                :300
            ] or None
            inflight[request_id] = placeholder  # shown as "compacting" in the Now table, never logged itself
            task = asyncio.ensure_future(write())  # finishes even if the app goes away: the summary is kept
            try:
                while not task.done():
                    yield b": compacting the conversation to fit the model (writing a summary)\n\n"
                    await asyncio.wait({task}, timeout=max(1.0, keepalive_s()))
            finally:
                inflight.pop(request_id, None)
            with contextlib.suppress(Exception):
                task.result()
            response = await serve(request, client, path, body, headers, query, allow_defer=False)
            if isinstance(response, StreamingResponse):
                # closed with us: when the app goes away mid-answer, its slot is released at once
                async with contextlib.aclosing(response.body_iterator) as chunks:
                    async for chunk in chunks:
                        yield chunk if isinstance(chunk, bytes) else chunk.encode()
            elif response.status_code >= 400:  # headers are sent: an error goes out as a stream event
                yield b"data: " + bytes(response.body).replace(b"\n", b" ") + b"\n\n"
            else:
                yield bytes(response.body)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-QueueRouter-Compacting": "summary"},
        )

    async def background_summary(
        key, client, session, payload, context, output, alias, step_model, priority, origin=None
    ) -> None:
        try:
            result = await summarise_request(
                client, session, payload, context, output, alias, step_model, priority, origin=origin
            )
            if result is not None and not result.reused:
                log.info(json.dumps({"event": "summary_background", "client": client.name, "result": result.label}))
        except Exception as exc:
            log.warning(json.dumps({"event": "summary_background_failed", "error": repr(exc)[:200]}))
        finally:
            summarising.discard(key)

    @dataclass
    class IdleWatch:
        """A conversation near its model's limit, for an update of its summary while it is quiet."""

        client: ClientKey
        session: str
        payload: dict
        context: int
        output: int
        alias: object
        step_model: str
        origin: Mapping[str, str] | None = None
        seen: float = dataclasses.field(default_factory=time.monotonic)
        made_for: str | None = dataclasses.field(default_factory=MADE_FOR.get)  # what its request asked for

    idle_watch: dict[str, IdleWatch] = {}

    def watch_idle(client, session, payload, result, context, output, alias, step_model, origin=None) -> None:
        """Remember a conversation whose request (after compaction) is above ~70% of its model's context,
        for an idle update of its summary; others are forgotten."""
        key = compaction_mod.conversation_key(client.name, session, payload.get("messages"))
        if not key or not session:
            return
        sent = result.payload if result is not None else payload
        if not cfg().compaction_idle_update or not compaction_mod.needed(
            sent, context, output, compaction_mod.IDLE_START_AT
        ):
            idle_watch.pop(key, None)
            return
        idle_watch.pop(key, None)
        idle_watch[key] = IdleWatch(client, session, payload, context, output, alias, step_model, origin)
        while len(idle_watch) > 50:  # each holds a whole conversation: keep only the most recent
            idle_watch.pop(next(iter(idle_watch)))

    async def idle_updates() -> None:
        """Every few seconds: conversations quiet for ~45 s (nothing of theirs in flight) get their summary
        extended at low priority, once, so the next message doesn't wait for it."""
        while True:
            await asyncio.sleep(5)
            now = time.monotonic()
            busy = {(r.fields["client"], r.fields["session"]) for r in inflight.values()}
            for key, watch in list(idle_watch.items()):
                if (watch.client.name, watch.session[:8]) in busy:
                    watch.seen = now  # still working: quiet time starts when it's done
                    continue
                if now - watch.seen > 600 or not cfg().compaction_idle_update:
                    idle_watch.pop(key, None)  # gone quiet for good, or switched off
                    continue
                if now - watch.seen < IDLE_AFTER_S:
                    continue
                idle_watch.pop(key, None)  # once per quiet period
                try:
                    with made_for(watch.made_for):
                        result = await summarise_request(
                            watch.client,
                            watch.session,
                            watch.payload,
                            watch.context,
                            watch.output,
                            watch.alias,
                            watch.step_model,
                            "low",
                            compaction_mod.IDLE_START_AT,
                            origin=watch.origin,
                        )
                    if result is not None and not result.reused:
                        log.info(
                            json.dumps(
                                {"event": "summary_idle_update", "client": watch.client.name, "result": result.label}
                            )
                        )
                except Exception as exc:
                    log.warning(json.dumps({"event": "summary_idle_failed", "error": repr(exc)[:200]}))

    # -- async jobs, files and batches (see app/jobs.py) -------------------------------------

    def job_error(exc: Exception) -> JSONResponse:
        return error_response(str(exc), 400, "invalid_request_error")

    async def json_body(request: Request) -> dict | JSONResponse:
        body = await read_body(request)
        if isinstance(body, Response):
            return body
        try:
            data = json.loads(body or b"{}")
        except ValueError:
            return error_response("the body must be JSON", 400, "invalid_request_error")
        return (
            data
            if isinstance(data, dict)
            else error_response("the body must be an object", 400, "invalid_request_error")
        )

    async def submit_job(client: ClientKey, body: dict) -> JSONResponse:
        try:
            job = jobs_mod.new_job(client.name, body)
        except jobs_mod.JobError as exc:
            return job_error(exc)
        await asyncio.to_thread(store.create_jobs, [job])
        row = await asyncio.to_thread(store.get_job, job["id"])
        return JSONResponse(jobs_mod.job_view(store, row, with_result=False), status_code=202)

    @app.post("/v1/jobs")
    async def jobs_create(request: Request):
        client, denied = authenticate(request)
        if denied:
            return denied
        body = await json_body(request)
        return body if isinstance(body, Response) else await submit_job(client, body)

    @app.get("/v1/jobs")
    async def jobs_list(request: Request):
        client, denied = authenticate(request)
        if denied:
            return denied
        q = request.query_params
        rows = await asyncio.to_thread(
            store.list_jobs,
            client.name,
            q.get("status"),
            q.get("tag"),
            q.get("batch_id"),
            min(1000, max(1, int(q.get("limit", "100")) if q.get("limit", "100").isdecimal() else 100)),
        )
        return {"object": "list", "data": [jobs_mod.job_view(store, r, with_result=False) for r in rows]}

    @app.get("/v1/jobs/{job_id}")
    async def jobs_get(job_id: str, request: Request):
        client, denied = authenticate(request)
        if denied:
            return denied
        row = await asyncio.to_thread(store.get_job, job_id, client.name)
        if row is None:
            return error_response(f"job '{job_id}' not found", 404, "not_found")
        return jobs_mod.job_view(store, row)

    @app.delete("/v1/jobs/{job_id}")
    async def jobs_cancel(job_id: str, request: Request):
        client, denied = authenticate(request)
        if denied:
            return denied
        row = await asyncio.to_thread(store.get_job, job_id, client.name)
        if row is None:
            return error_response(f"job '{job_id}' not found", 404, "not_found")
        await asyncio.to_thread(store.cancel_jobs, [job_id])
        if row["batch_id"]:
            await asyncio.to_thread(jobs_mod.finish_batch_if_done, store, row["batch_id"])
        return jobs_mod.job_view(store, await asyncio.to_thread(store.get_job, job_id), with_result=False)

    @app.post("/v1/schedules")
    async def schedules_create(request: Request):
        client, denied = authenticate(request)
        if denied:
            return denied
        body = await json_body(request)
        if isinstance(body, Response):
            return body
        try:
            schedule = jobs_mod.new_schedule(client.name, body)
        except jobs_mod.JobError as exc:
            return job_error(exc)
        await asyncio.to_thread(store.create_schedule, schedule)
        row = await asyncio.to_thread(store.get_schedule, schedule["id"])
        return JSONResponse(jobs_mod.schedule_view(store, row), status_code=201)

    @app.get("/v1/schedules")
    async def schedules_list(request: Request):
        client, denied = authenticate(request)
        if denied:
            return denied
        rows = await asyncio.to_thread(store.list_schedules, client.name)
        return {"object": "list", "data": [jobs_mod.schedule_view(store, r) for r in rows]}

    async def own_schedule(request: Request, schedule_id: str):
        client, denied = authenticate(request)
        if denied:
            return None, denied
        row = await asyncio.to_thread(store.get_schedule, schedule_id, client.name)
        if row is None:
            return None, error_response(f"schedule '{schedule_id}' not found", 404, "not_found")
        return row, None

    @app.get("/v1/schedules/{schedule_id}")
    async def schedules_get(schedule_id: str, request: Request):
        row, denied = await own_schedule(request, schedule_id)
        return denied or jobs_mod.schedule_view(store, row)

    @app.patch("/v1/schedules/{schedule_id}")
    async def schedules_patch(schedule_id: str, request: Request):
        """Pause / resume: ``{"enabled": false}``."""
        row, denied = await own_schedule(request, schedule_id)
        if denied:
            return denied
        body = await json_body(request)
        if isinstance(body, Response):
            return body
        if not isinstance(body.get("enabled"), bool):
            return error_response("only 'enabled' (true/false) can be changed", 400, "invalid_request_error")
        fields: dict = {"enabled": body["enabled"]}
        if body["enabled"]:  # resuming: next run from now, not the missed ones
            fields["next_run"] = cron_mod.parse(row["cron"]).next_after(time.time())
        await asyncio.to_thread(store.set_schedule, schedule_id, **fields)
        return jobs_mod.schedule_view(store, await asyncio.to_thread(store.get_schedule, schedule_id))

    @app.delete("/v1/schedules/{schedule_id}")
    async def schedules_delete(schedule_id: str, request: Request):
        row, denied = await own_schedule(request, schedule_id)
        if denied:
            return denied
        await asyncio.to_thread(store.delete_schedule, schedule_id)
        return {"id": schedule_id, "object": "schedule", "deleted": True}

    @app.post("/v1/schedules/{schedule_id}/run")
    async def schedules_run(schedule_id: str, request: Request):
        """Run now (once), without changing the schedule."""
        row, denied = await own_schedule(request, schedule_id)
        if denied:
            return denied
        job_id = await asyncio.to_thread(jobs_mod.fire_schedule, store, row, time.time(), True)
        return JSONResponse(
            jobs_mod.job_view(store, await asyncio.to_thread(store.get_job, job_id), with_result=False), status_code=202
        )

    @app.post("/v1/files")
    async def files_upload(request: Request):
        client, denied = authenticate(request)
        if denied:
            return denied
        max_bytes = int(cfg().max_body_mb * 1024 * 1024)
        async with request.form(max_files=1, max_part_size=max_bytes) as form:
            upload, purpose = form.get("file"), str(form.get("purpose", ""))
            if purpose != "batch":
                return error_response("only purpose=batch is supported", 400, "invalid_request_error")
            if upload is None or isinstance(upload, str):
                return error_response("'file' is required", 400, "invalid_request_error")
            data = await upload.read(max_bytes + 1)
            if len(data) > max_bytes:
                return error_response(f"file exceeds {cfg().max_body_mb} MB", 413, "request_too_large")
            try:
                data.decode("utf-8")
            except UnicodeDecodeError:
                return error_response("the file must be UTF-8 JSONL", 400, "invalid_request_error")
            row = await asyncio.to_thread(
                store.create_file, jobs_mod.new_id("file"), client.name, purpose, upload.filename or "input.jsonl", data
            )
        return jobs_mod.file_view(row)

    async def own_file(request: Request, file_id: str):
        client, denied = authenticate(request)
        if denied:
            return None, denied
        row = await asyncio.to_thread(store.get_file, file_id, client.name)
        if row is None:
            return None, error_response(f"file '{file_id}' not found", 404, "not_found")
        return row, None

    @app.get("/v1/files/{file_id}")
    async def files_get(file_id: str, request: Request):
        row, denied = await own_file(request, file_id)
        return denied or jobs_mod.file_view(row)

    @app.get("/v1/files/{file_id}/content")
    async def files_content(file_id: str, request: Request):
        row, denied = await own_file(request, file_id)
        if denied:
            return denied
        return Response(store.file_content(row), media_type="application/jsonl")

    @app.delete("/v1/files/{file_id}")
    async def files_delete(file_id: str, request: Request):
        row, denied = await own_file(request, file_id)
        if denied:
            return denied
        await asyncio.to_thread(store.delete_file, file_id, row["client"])
        return {"id": file_id, "object": "file", "deleted": True}

    @app.post("/v1/batches")
    async def batches_create(request: Request):
        client, denied = authenticate(request)
        if denied:
            return denied
        body = await json_body(request)
        if isinstance(body, Response):
            return body
        endpoint = str(body.get("endpoint", ""))
        window = str(body.get("completion_window", "24h"))
        if endpoint not in jobs_mod.BATCH_ENDPOINTS:
            return error_response(
                f"endpoint must be one of {', '.join(jobs_mod.BATCH_ENDPOINTS)}", 400, "invalid_request_error"
            )
        if window not in jobs_mod.WINDOWS:
            return error_response("completion_window must be 24h", 400, "invalid_request_error")
        source = await asyncio.to_thread(store.get_file, str(body.get("input_file_id", "")), client.name)
        if source is None:
            return error_response("input_file_id not found", 400, "invalid_request_error")
        batch_id, now = jobs_mod.new_id("batch"), time.time()
        try:
            batch_jobs = jobs_mod.batch_jobs(
                client.name, batch_id, endpoint, store.file_content(source), now + jobs_mod.WINDOWS[window]
            )
        except jobs_mod.JobError as exc:
            return job_error(exc)
        await asyncio.to_thread(store.create_jobs, batch_jobs)  # first: a batch is never seen without its jobs
        await asyncio.to_thread(
            store.create_batch,
            {
                "id": batch_id,
                "client": client.name,
                "endpoint": endpoint,
                "input_file_id": source["id"],
                "completion_window": window,
                "created": now,
                "expires_at": now + jobs_mod.WINDOWS[window],
                "total": len(batch_jobs),
                "metadata": body.get("metadata"),
            },
        )
        return jobs_mod.batch_view(store, await asyncio.to_thread(store.get_batch, batch_id))

    @app.get("/v1/batches")
    async def batches_list(request: Request):
        client, denied = authenticate(request)
        if denied:
            return denied
        limit = request.query_params.get("limit", "20")
        rows = await asyncio.to_thread(
            store.list_batches,
            client.name,
            min(100, int(limit) if limit.isdecimal() else 20),
            request.query_params.get("after"),
        )
        data = [jobs_mod.batch_view(store, r) for r in rows]
        return {
            "object": "list",
            "data": data,
            "first_id": data[0]["id"] if data else None,
            "last_id": data[-1]["id"] if data else None,
            "has_more": len(data) == int(limit if limit.isdecimal() else 20),
        }

    @app.get("/v1/batches/{batch_id}")
    async def batches_get(batch_id: str, request: Request):
        client, denied = authenticate(request)
        if denied:
            return denied
        row = await asyncio.to_thread(store.get_batch, batch_id, client.name)
        if row is None:
            return error_response(f"batch '{batch_id}' not found", 404, "not_found")
        return jobs_mod.batch_view(store, row)

    @app.post("/v1/batches/{batch_id}/cancel")
    async def batches_cancel(batch_id: str, request: Request):
        client, denied = authenticate(request)
        if denied:
            return denied
        row = await asyncio.to_thread(store.get_batch, batch_id, client.name)
        if row is None:
            return error_response(f"batch '{batch_id}' not found", 404, "not_found")
        if row["status"] == "in_progress":
            await asyncio.to_thread(store.update_batch, batch_id, status="cancelling", cancelled_at=time.time())
            await asyncio.to_thread(store.cancel_jobs, None, batch_id)
            await asyncio.to_thread(jobs_mod.finish_batch_if_done, store, batch_id)
        return jobs_mod.batch_view(store, await asyncio.to_thread(store.get_batch, batch_id))

    def passthrough_allowed(path: str) -> bool:
        allowed = (p.strip().strip("/").removeprefix("v1/") for p in cfg().passthrough_get_paths.split(","))
        return any(path == p or path.startswith(f"{p}/") for p in allowed if p)

    @app.get("/v1/{path:path}")
    async def passthrough_get(path: str, request: Request):
        """Other GETs: refused, unless the path is one the admin lets through (Settings): then it goes to the
        first usable upstream, with that upstream's key, without a slot. Open by default it would let any
        client read the provider account behind the key (credits, key details)."""
        _, denied = authenticate(request)
        if denied:
            return denied
        if unavailable := not_configured():
            return unavailable
        if odd_path(path):
            return error_response("unsupported path", 404, "not_found")
        if not passthrough_allowed(path):
            return error_response(
                f"GET /v1/{path} isn't served by QueueRouter (an admin can let it through to the provider in Settings)",
                404,
                "not_found",
            )
        target = next(t for t in snapshot.upstreams.values() if t.usable)
        url = f"{target.upstream.base_url}/{path}" + (f"?{request.url.query}" if request.url.query else "")
        try:
            resp = await app.state.client.get(
                url,
                headers=upstream_headers(request.headers, target.api_key),
                timeout=httpx.Timeout(cfg().upstream_read_timeout_s, connect=cfg().upstream_connect_timeout_s),
            )
        except httpx.HTTPError as exc:
            return error_response(f"upstream unreachable: {type(exc).__name__}", 502, "upstream_error")
        return Response(resp.content, resp.status_code, headers=response_headers(resp.headers))

    async def read_body(request: Request) -> bytes | JSONResponse:
        """The request body, or a 413 when it's larger than allowed (also without Content-Length)."""
        max_body = int(cfg().max_body_mb * 1024 * 1024)
        declared = request.headers.get("content-length")
        if declared and declared.isdecimal() and int(declared) > max_body:
            return error_response(f"request body exceeds {cfg().max_body_mb} MB", 413, "request_too_large")
        chunks, size = [], 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > max_body:
                return error_response(f"request body exceeds {cfg().max_body_mb} MB", 413, "request_too_large")
            chunks.append(chunk)
        return b"".join(chunks)

    # -- API adapters: Anthropic Messages and OpenAI Responses over chat completions ---------

    def adapter_headers(request: Request, tag: str) -> dict[str, str]:
        headers = {k: v for k, v in request.headers.items() if not k.lower().startswith("anthropic-")}
        tags = headers.get("x-queuerouter-tags", "")
        headers["x-queuerouter-tags"] = f"{tags},{tag}" if tags else tag
        return headers

    def kept_headers(response: Response) -> dict[str, str]:
        return {
            k: v
            for k, v in response.headers.items()
            if k.lower().startswith("x-queuerouter-") or k.lower() in ("x-request-id", "x-queue-wait-ms", "retry-after")
        }

    def log_refusal(request: Request, client: ClientKey, path: str, status: int, message: str, model) -> None:
        """A request QueueRouter turned away before queueing it, on the Requests page too: the app sees only the
        answer (a model not allowed for the key, a request an adapter can't translate...)."""
        rlog = RequestLog(f"qr-{uuid.uuid4().hex[:12]}", "POST", path, client_ip(request, bootstrap.trusted_proxies))
        rlog.fields.update(
            client=client.name,
            model=model if isinstance(model, str) else None,
            user_agent=(request.headers.get("user-agent") or "")[:300] or None,
            client_headers=client_identity(request.headers, None),
        )
        rlog.finish(stats, outcome="refused" if status < 500 else "error", status=status, error=message[:500])

    def adapter_refused(request: Request, client: ClientKey, path: str, message: str, payload) -> None:
        """A request an API adapter couldn't translate."""
        model = payload.get("model") if isinstance(payload, dict) else None
        log_refusal(request, client, path, 400, message, model)

    def anthropic_denied(response: Response) -> JSONResponse:
        return JSONResponse(
            anthropic_api.from_openai_error(response.status_code, response.body),
            status_code=response.status_code,
            headers=kept_headers(response),
        )

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        client, denied = authenticate(request)
        if denied:
            return anthropic_denied(denied)
        body = await read_body(request)
        if isinstance(body, Response):
            return anthropic_denied(body)
        payload = None
        try:
            payload = json.loads(body)
            chat = anthropic_api.to_chat(payload)
            effort = anthropic_api.effort_of(payload)
        except (ValueError, AttributeError, KeyError, TypeError) as exc:  # not JSON, or fields of the wrong kind
            message = str(exc) if isinstance(exc, anthropic_api.Unsupported) else "the body isn't a valid request"
            adapter_refused(request, client, "/v1/messages", message, payload)
            return JSONResponse(anthropic_api.error(400, message), status_code=400)
        model = str(payload.get("model") or "")
        headers = adapter_headers(request, "api:anthropic")
        if effort:  # passed on only to a model whose thinking levels are known (build_request)
            headers["x-queuerouter-effort"] = effort
        thinking = anthropic_api.wants_thinking(payload)  # the model's reasoning as thinking blocks
        seen = anthropic_api.used_ids(payload)  # a new tool call doesn't reuse an id of the conversation
        rounds = SearchRounds(request, client, chat, headers, anthropic_api.search_tool(payload))
        response = await rounds.ask()
        if isinstance(response, StreamingResponse):
            translation = anthropic_api.Translation(model, thinking, seen)
            return StreamingResponse(
                rounds.stream(response, translation),
                media_type="text/event-stream",
                headers={**kept_headers(response), "Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return await rounds.whole(response, model, thinking, seen)

    class SearchRounds:
        """One /v1/messages request, asked of the model once or, with Claude's web search tool, in rounds: the model
        has the tool as a function, and when it calls it, QueueRouter runs the search itself (Settings > Web search)
        and asks again with the results, up to the tool's ``max_uses``. The app gets one message, with the searches
        in it as Claude's own server tool blocks. Each round is a request of its own on the Requests page."""

        def __init__(self, request: Request, client: ClientKey, chat: dict, headers: dict, tool: dict | None) -> None:
            self.request, self.client, self.chat, self.headers, self.tool = request, client, chat, headers, tool
            self.name = str((tool or {}).get("name") or "web_search")
            uses = (tool or {}).get("max_uses")
            self.left = min(uses, MAX_SEARCHES) if isinstance(uses, int) and uses > 0 else DEFAULT_SEARCHES

        async def ask(self) -> Response:
            return await serve(
                self.request, self.client, "chat/completions", json.dumps(self.chat).encode(), self.headers, ""
            )

        def searches(self, calls: list[dict]) -> list[dict]:
            """The calls of QueueRouter's search among a round's tool calls ({id, name, arguments})."""
            return [c for c in calls if self.tool is not None and c["name"] == self.name]

        async def search(self, call: dict) -> tuple[str, list[dict] | None, str, str]:
            """(query, results, Claude's error code or "", what the model is told) for one search call."""
            query = websearch.call_argument({"function": {"arguments": call["arguments"]}}, "query")
            if self.left <= 0:
                return query, None, "max_uses_exceeded", "The search limit is reached: answer with what you have."
            self.left -= 1
            try:
                found = (await web_search(query, SEARCH_RESULTS)).results
            except websearch.SearchError as exc:
                reason = str(exc)
                code = (
                    "invalid_input"
                    if reason.startswith("refused") or reason == "empty query"
                    else "too_many_requests"
                    if "HTTP 429" in reason
                    else "unavailable"
                )
                return query, None, code, f"Web search failed: {reason}"
            found = anthropic_api.within_domains(found, self.tool or {})
            return query, found, "", websearch.results_text(query, found)

        def next_round(self, text: str, calls: list[dict], told: list[str]) -> None:
            """The model's turn and the search results go into the conversation; past the limit the tool goes."""
            for call in calls:
                call["id"] = call["id"] or f"call_{uuid.uuid4().hex[:24]}"
            asked = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["name"], "arguments": c["arguments"] or "{}"},
                }
                for c in calls
            ]
            self.chat["messages"].append({"role": "assistant", "content": text or None, "tool_calls": asked})
            for call, content in zip(calls, told, strict=True):
                self.chat["messages"].append({"role": "tool", "tool_call_id": call["id"], "content": content})
            self.chat.pop("tool_choice", None)  # a forced search is done: the model decides now
            if self.left <= 0:
                tools = [t for t in self.chat.get("tools") or [] if (t.get("function") or {}).get("name") != self.name]
                self.chat["tools"] = tools
                if not tools:
                    self.chat.pop("tools")

        async def stream(
            self, response: StreamingResponse, translation: anthropic_api.Translation
        ) -> AsyncIterator[bytes]:
            while True:
                async for event in translation.feed(response.body_iterator):
                    yield event
                if translation.failed:
                    return
                calls = list(translation.calls.values())
                searches = self.searches(calls)
                if not searches:
                    yield translation.tool_uses()
                    yield translation.end()
                    return
                told = []
                for call in searches:
                    yield translation.ping()  # the search can take a few seconds
                    query, found, failure, content = await self.search(call)
                    yield translation.web_search(self.name, query, found, failure)
                    told.append(content)
                self.next_round(translation.text, searches, told)
                response = await self.ask()
                if not isinstance(response, StreamingResponse):  # refused or failed before it started
                    yield translation.error(response.status_code, response.body)
                    return

        async def whole(self, response: Response, model: str, thinking: bool, seen: set[str]) -> Response:
            content: list[dict] = []
            searched = 0
            while True:
                if response.status_code >= 400:
                    return anthropic_denied(response)
                try:
                    body = json.loads(response.body)
                    message = anthropic_api.from_chat(body, model, thinking, seen)
                    calls = anthropic_api.chat_calls(body)
                except (ValueError, AttributeError):
                    return JSONResponse(
                        anthropic_api.error(502, "the upstream answer was not valid JSON"), status_code=502
                    )
                searches = self.searches(calls)
                if not searches:
                    message["content"] = content + message["content"]
                    if searched:
                        message["usage"]["server_tool_use"] = {"web_search_requests": searched}
                    return JSONResponse(message, headers=kept_headers(response))
                content += [b for b in message["content"] if b["type"] in ("thinking", "text")]
                told = []
                for call in searches:
                    query, found, failure, said = await self.search(call)
                    content += anthropic_api.search_blocks(self.name, query, found, failure)
                    told.append(said)
                    searched += 1
                text = "".join(b["text"] for b in message["content"] if b["type"] == "text")
                self.next_round(text, searches, told)
                response = await self.ask()

    @app.post("/v1/messages/count_tokens")
    async def anthropic_count_tokens(request: Request):
        """An estimate (about 4 characters per token); good enough for clients deciding to compact."""
        client, denied = authenticate(request)
        if denied:
            return anthropic_denied(denied)
        body = await read_body(request)
        if isinstance(body, Response):
            return anthropic_denied(body)
        try:
            payload = json.loads(body)
            material = json.dumps([payload.get("system"), payload.get("messages"), payload.get("tools")])
        except (ValueError, AttributeError):
            return JSONResponse(anthropic_api.error(400, "the body must be JSON"), status_code=400)
        return {"input_tokens": max(1, len(material) // 4)}

    @app.post("/v1/responses")
    async def openai_responses(request: Request):
        client, denied = authenticate(request)
        if denied:
            return denied
        body = await read_body(request)
        if isinstance(body, Response):
            return body
        payload = None
        try:
            payload = json.loads(body)
            history: list[dict] = []
            previous = payload.get("previous_response_id") if isinstance(payload, dict) else None
            if previous:
                found = await asyncio.to_thread(store.load_response, str(previous), client.name)
                if found is None:
                    return error_response(
                        f"previous response '{previous}' not found (expired, not stored, or from another key)",
                        400,
                        "previous_response_not_found",
                    )
                history = found
            chat, turn = responses_api.to_chat(payload, history)
        except (ValueError, AttributeError, KeyError, TypeError) as exc:  # not JSON, or fields of the wrong kind
            message = str(exc) if isinstance(exc, responses_api.Unsupported) else "the body isn't a valid request"
            adapter_refused(request, client, "/v1/responses", message, payload)
            return error_response(message, 400, "invalid_request_error")
        model = str(payload.get("model") or "")
        response_id = responses_api.new_id("resp")

        def remember(final: dict) -> None:
            if payload.get("store", True) is False or final.get("status") == "failed":
                return
            conversation = [*history, *turn, responses_api.assistant_message(final["output"])]
            try:
                store.save_response(response_id, client.name, conversation)
            except Exception as exc:  # the answer itself still goes out
                log.error(json.dumps({"event": "response_store_failed", "error": repr(exc)[:200]}))

        response = await serve(
            request,
            client,
            "chat/completions",
            json.dumps(chat).encode(),
            adapter_headers(request, "api:responses"),
            "",
        )
        if isinstance(response, StreamingResponse):
            return StreamingResponse(
                responses_api.stream(response.body_iterator, payload, response_id, model, remember),
                media_type="text/event-stream",
                headers={**kept_headers(response), "Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        if response.status_code >= 400:
            return response
        try:
            final = responses_api.from_chat(json.loads(response.body), payload, response_id, model)
        except (ValueError, AttributeError):
            return error_response("the upstream answer was not valid JSON", 502, "upstream_error")
        remember(final)
        return JSONResponse(final, headers=kept_headers(response))

    @app.post("/v1/{path:path}")
    async def queued_post(path: str, request: Request):
        client, denied = authenticate(request)
        if denied:
            return denied
        if odd_path(path):
            return error_response("unsupported path", 404, "not_found")
        if unavailable := not_configured() or mode_refusal():
            return unavailable

        body = await read_body(request)
        if isinstance(body, Response):
            return body
        if request.headers.get("x-queuerouter-async", "").strip().lower() in ("1", "true", "yes"):
            try:
                payload = json.loads(body)
            except ValueError:
                return error_response("the body must be JSON", 400, "invalid_request_error")
            wanted = request.headers.get("x-queuerouter-priority", "low").strip().lower()
            tags = request.headers.get("x-queuerouter-tags", "")
            return await submit_job(
                client, {"request": payload, "endpoint": f"/v1/{path}", "priority": wanted, "tags": tags}
            )
        if path == media_mod.VIDEO_PATH and b"data:" in body:  # inline media for Qwen: hosted, and sent as links
            try:
                payload = json.loads(body)
            except ValueError:
                payload = None
            if isinstance(payload, dict) and served_on_qwen(payload.get("model")):
                body = json.dumps(await host_inline(request, client, payload)).encode()
        if path == media_mod.TRANSCRIBE_PATH and (
            (fields := media_mod.form_fields(body, request.headers.get("content-type", ""))) is not None
            and served_on_qwen(fields.get("model"))
        ):  # an upload for Qwen, which takes the audio inside JSON: that JSON (other providers get the upload)
            headers = {k: v for k, v in request.headers.items() if k.lower() != "content-type"}
            headers["content-type"] = "application/json"
            return await serve(request, client, path, json.dumps(fields).encode(), headers)
        return await serve(request, client, path, body)

    def served_on_qwen(model) -> bool:
        """Whether ``model`` (as an app names it: an alias, an ID for apps, "model@provider") is on Qwen Cloud."""
        if not isinstance(model, str) or not model:
            return False
        alias = snapshot.aliases.get(model)
        model = alias.target_model if alias else model
        named = app_ids().to.get(model)
        if named is not None:
            return any(t.upstream.name == named[1] and media_mod.qwen(t.upstream) for t in snapshot.upstreams.values())
        bare, pins = split_pin(model)
        return any(
            media_mod.qwen(t.upstream) and (not pins or t.id in pins) and bare in (catalogs.ids(t.id) or ())
            for t in snapshot.upstreams.values()
        )

    async def serve(
        request: Request,
        client: ClientKey,
        path: str,
        body: bytes,
        headers: dict[str, str] | None = None,
        query: str | None = None,
        allow_defer: bool = True,
        allow_council: bool = True,
        internal: bool = False,
        via: tuple[str, ...] = (),
        then: tuple[tuple[str, int], ...] = (),
        start: int = 0,
        parent: str | None = None,
        place: list | None = None,
        edited: frozenset[int] = frozenset(),
        raw: bool = False,
    ) -> Response:
        """Everything after authentication: policies, aliases/fallbacks, queueing, forwarding.
        Used by the API and by the admin Playground (which passes its own clean ``headers``).
        ``allow_defer``: a streaming request that must wait for a summary is answered at once (see
        deferred_response) and served again once the summary is ready. A request forwarded from another alias
        (Hop): ``via`` the aliases it came through (the first is what the app asked for, already let in), ``then``
        where it goes on if this alias runs out, ``start`` where in this alias's list it begins, ``parent`` the
        request it was forwarded from, ``place`` that one's place in the queue (kept, and not counted again),
        ``edited`` the prompt edits already made to it (its body has them)."""
        if unavailable := not_configured() or mode_refusal():
            return unavailable
        original_body = body  # what a forwarded request starts from (``body`` changes below)
        request_headers = headers if headers is not None else dict(request.headers)
        try:
            payload = json.loads(body) if body else {}
        except ValueError:  # e.g. multipart (audio transcriptions): forwarded as it is, no rules written into it
            payload = None
        model = payload.get("model") if isinstance(payload, dict) else None
        model = asked = model if isinstance(model, str) else None
        alias = snapshot.aliases.get(model) if model else None
        ids = app_ids() if model and not alias and not internal else None
        # a model's ID for apps: its real ID, only on that provider. A real ID one provider offers stays as it is
        # (the body unchanged, an upstream whose list isn't in yet still a candidate)
        if ids and model in ids.to and (ids.to[model][0] != model or model in ids.several):
            model = "{}@{}".format(*ids.to[model])
            payload["model"] = model
        target_model = alias.target_model if alias else model
        bare_target, target_pin = split_pin(target_model)

        def refused(answer: Response) -> Response:
            """QueueRouter's own no, on the Requests page too."""
            try:
                message = str(json.loads(answer.body)["error"]["message"])
            except (ValueError, KeyError, TypeError):
                message = f"HTTP {answer.status_code}"
            log_refusal(request, client, f"/v1/{path}", answer.status_code, message, model)
            return answer

        if ids and model in ids.shared:  # several providers offer it: the app picks one, QueueRouter doesn't
            choices = ", ".join(ids.shared[model])
            return refused(
                error_response(
                    f"model '{model}' is offered by several providers: use one of {choices}", 400, "model_ambiguous"
                )
            )
        # The group's list lets in an alias by its name only, not the model it sends to; a model by its ID for apps,
        # the real one with its provider, or the real one alone unless an alias has that name (then it's the alias's)
        if alias:
            allowed_by = {alias.name}
        else:
            allowed_by = {model, asked} | ({bare_target} if bare_target not in snapshot.aliases else set())
            if ids and asked in ids.to:  # its ID with the provider and without (Settings: provider in every ID)
                pair = ids.to[asked][::-1]
                allowed_by |= {ids.of.get(pair), ids.bare.get(pair)} - {None}
        # QueueRouter's own requests (council members, judge, summaries) serve a request already admitted: the
        # client's model list and queue limits apply to that request, not to the models working on it
        if not internal and not via and (refusal := policy_refusal(client, asked or model, allowed_by)):
            return refused(refusal)
        if not internal:  # an app's request: what QueueRouter does for it from here on counts under what it asked for
            asked_for = via[0] if via else model
            MADE_FOR.set(asked_for if isinstance(asked_for, str) and asked_for else None)
        # The chain: the requested model, or the alias's model then its fallbacks (from ``start``). Another alias in
        # it is forwarded to (Hop): the request is served as one for that alias, its whole way (council,
        # orchestrator, answer check, its fallbacks), and comes back here for what follows it if that runs out.
        if alias:
            entries = [(alias.target_model, alias.upstream_ids), *((name, ()) for name in alias.fallbacks)][start:]
        else:
            entries = [(target_model or "", ())]  # "": no model named
        forwards = alias is not None and isinstance(payload, dict)  # a body that isn't JSON goes as it is
        cut = next((i for i, (name, _) in enumerate(entries) if forwards and name in snapshot.aliases), len(entries))
        hop = None
        if cut < len(entries):  # another alias in its list: its own models before it, then that alias
            back = ((alias.name, start + cut + 1),) if cut + 1 < len(entries) else ()
            hop = Hop(entries[cut][0], 0, back + then)
        elif then:  # forwarded here: after its own list, back to the alias it came from
            hop = Hop(then[0][0], then[0][1], then[1:])
        own_after = len(entries) > 1  # models of its own after the first, an alias among them
        entries = entries[:cut]
        edit_outcome: edits_mod.Outcome | None = None  # what this alias's (and the client's) prompt edits did
        done_edits = edited

        async def forward(onward: Hop, from_id: str | None, spot: list | None) -> Response:
            """This request served as one for another alias (``onward``), its whole way, from what the app sent
            (with the prompt edits made here: that alias makes only its own)."""
            came = (*via, alias.name) if alias else via
            if len(came) > MAX_FORWARDS:
                stuck = f"model '{came[0]}' was forwarded through {len(came)} aliases: do they loop?"
                return refused(error_response(stuck, 508, "alias_loop"))
            changed = json.loads(original_body)
            changed["model"] = onward.alias
            if edit_outcome is not None and isinstance(changed.get("messages"), list):
                edit_outcome.replay(changed["messages"])
            return await serve(
                request,
                client,
                path,
                json.dumps(changed).encode(),
                headers,
                query,
                allow_defer=False,  # served again later it would lose its way; a summary is written meanwhile
                allow_council=onward.start == 0 and not internal,  # its council; not again when coming back
                internal=internal,
                via=came,
                then=onward.then,
                start=onward.start,
                parent=from_id,
                place=spot,
                edited=done_edits,
            )

        if not entries:  # its model is another alias, or nothing of its own is left: straight on
            if hop is not None:
                return await forward(hop, parent, place)
            return refused(error_response(f"alias '{asked}' has no model", 404, "model_not_found"))
        first, first_pin = split_pin(entries[0][0] or None)
        checked = cfg().unknown_model_check and len(entries) == 1 and hop is None and not first_pin
        if checked and (missing := unknown_model(first, alias, internal, entries[0][1])) is not None:
            return refused(missing)  # with fallbacks it moves on; a pinned upstream decides
        # its conversation as the app started it: prompt edits (below) don't make it another one
        session = session_key(request_headers, client.name, payload)
        request_id = f"qr-{uuid.uuid4().hex[:12]}"
        # Prompt edits (app/edits.py): the alias's, then the group's and the client's, on the app's requests (not on
        # QueueRouter's own: council members, judges, summaries, checks). Every model of the alias gets the result.
        if not internal and isinstance(payload, dict) and isinstance(payload.get("messages"), list):
            if chosen := chosen_edits(alias, client, edited):
                record = client.policy.logs_content(time.time())  # the texts only with content logging on
                asker = edit_asker(client, request_headers, request_id)
                edit_outcome = await edit_engine.apply(payload["messages"], chosen, asker, record)
                done_edits = edited | {e.id for e in chosen}
                if edit_outcome.refusal:
                    return refused(error_response(edit_outcome.refusal, 502, "prompt_edit_failed"))
        prompt_changed = edit_outcome is not None and bool(edit_outcome.finals or edit_outcome.inserted)
        if allow_council and alias and alias.council != "off" and isinstance(payload, dict):
            lane = request_lane(request_headers, client)
            auto = "opencode" if "x-opencode-session-id" in request_headers else None
            tags = parse_tags(client.policy.tags, request_headers.get("x-queuerouter-tags"), auto)
            low = lane == LANES["low"]
            continues = (  # an orchestrator with a notebook here carries on after the app ran its tools
                alias.council == "orchestrate"
                and not low
                and alias.council_members
                and isinstance(payload.get("messages"), list)
                and payload["messages"]
                and isinstance(payload["messages"][-1], dict)
                and payload["messages"][-1].get("role") == "tool"
                and bool(await asyncio.to_thread(load_notebook, notebook_key(client, request_headers, payload)))
            )
            if continues or council_mod.applies(alias, payload, tags, low):
                compacted = council_compacted(client, alias, payload, request_headers)
                onward = {"via": via, "then": then, "parent": parent, "place": place}  # when forwarded here
                return await run_council(
                    request,
                    client,
                    alias,
                    compacted,
                    request_headers,
                    lane,
                    tags,
                    path,
                    body,
                    query,
                    payload,
                    onward,
                    (request_id, edit_outcome),
                )
        if alias and own_after:  # when it moves on: its own ticks while it has more of its own
            triggers = frozenset(alias.fallback_on)
        elif hop is not None and (outer := snapshot.aliases.get(hop.alias)) is not None:
            triggers = frozenset(outer.fallback_on)  # only its model, then back: the alias it came from decides
        else:
            triggers = frozenset()
        more = len(entries) > 1 or hop is not None  # something to move on to
        check = None  # the alias's answer check: chat completions from apps (not QueueRouter's own requests)
        if alias and more and not internal and path == "chat/completions" and isinstance(payload, dict):
            chain = tuple(
                taggers_mod.Link(step, tagger, tagger.model or alias.target_model)
                for step in alias.tag_chain
                if (tagger := snapshot.taggers.get(step.tagger)) is not None
            )
            # rules on, and those watching when there are taggers whose decisions they are measured by
            live = ("on", "watch") if chain else ("on",)
            rules = tuple(r for i in alias.answer_rules if (r := snapshot.rules.get(i)) is not None and r.state in live)
            if rules or chain:
                check = Check(
                    client,
                    rules,
                    alias.check_kinds,
                    chain,
                    snapshot.tags,
                    alias.check_when,
                    alias.spot_checks,
                    alias.id,
                    alias.learn_rules if chain else "off",
                )
        param_changes = []
        strip_usage = False  # usage asked for here, not by the app: its chunk is left out of the app's stream
        if isinstance(payload, dict):
            options = payload.get("stream_options")
            wants = isinstance(options, dict) and options.get("include_usage") is True
            if payload.get("stream") is True and path in ("chat/completions", "completions") and not wants:
                payload["stream_options"] = {**(options if isinstance(options, dict) else {}), "include_usage": True}
                strip_usage = True  # without it most providers send no token counts for a stream
            alias_rules = rules_of(alias.params if alias else "")
            client_rules = rules_of(client.policy.params)
            if alias_rules or client_rules:
                param_changes = apply_rules(payload, alias_rules, client_rules)
        steps: list[Step] = []
        too_long_for: tuple | None = None
        # fast mode: the alias's own model (not its fallbacks), where Synthetic may serve it
        fast_first = alias is not None and alias.fast and start == 0 and path != "embeddings"
        for i, (named, ticked) in enumerate(entries):
            step_model, pin = split_pin(named or None)  # "model@upstream": only that upstream ("": none named)
            only = pin or ticked
            # models hidden on an upstream: for aliases and QueueRouter's own calls, not a client's own model@upstream
            step_candidates = candidates_for(step_model, only, raw=alias is not None or internal)
            if not step_candidates:
                continue
            if not isinstance(payload, dict):  # not JSON: forward as-is, no chain
                steps.append(Step(step_model, step_candidates, body))
                break
            step_payload = dict(payload)
            if alias or i > 0 or pin:
                step_payload["model"] = step_model  # the upstream gets the real model name
            context = model_context(step_model, step_candidates)
            real_context = context  # the provider's own figure (compaction below works in estimate units)
            fit = cfg().context_check  # an answer size the model can't give is lowered, not refused (fit_output)
            most = model_output(step_model, step_candidates) if fit else None
            lowered = fit and fit_output(step_payload, real_context, stats.ratio(step_model), most)
            compaction = None
            later = i < len(entries) - 1 or hop is not None  # a model, or an alias, after this one
            bigger_next = "context" in triggers and later  # a fallback loses nothing: prefer it
            if alias and alias.compact != "off" and context and not (bigger_next and too_long(step_payload, context)):
                output = requested_output(step_payload) or min(DEFAULT_OUTPUT, context // 8)
                context = int(context / stats.ratio(step_model))  # in estimate units: providers count more
                result = None
                if alias.compact == "summarise" and isinstance(step_payload.get("messages"), list):
                    priority = LANE_NAMES[request_lane(request_headers, client)]
                    full = step_payload
                    if (
                        allow_defer
                        and step_payload.get("stream") is True
                        and summary_would_block(client, session, step_payload, context, output)
                    ):
                        write = functools.partial(
                            summarise_request,
                            client,
                            session,
                            step_payload,
                            context,
                            output,
                            alias,
                            step_model,
                            priority,
                            origin=request_headers,
                        )
                        return deferred_response(request, client, path, body, headers, query, write, model, priority)
                    result = await summarise_request(
                        client,
                        session,
                        step_payload,
                        context,
                        output,
                        alias,
                        step_model,
                        priority,
                        background=True,
                        write=allow_defer or not step_payload.get("stream"),
                        origin=request_headers,
                    )
                    watch_idle(client, session, full, result, context, output, alias, step_model, request_headers)
                if result is None:  # trim mode, or a summary couldn't be written: trim instead
                    plans.idle_s = cfg().compaction_idle_minutes * 60
                    start = compaction_mod.conversation_key(client.name, session, step_payload.get("messages"))
                    key = f"{start}:{step_model}" if start else None  # per conversation start, like summaries
                    result = compact_request(step_payload, context, output, plans, key)
                if result is not None:
                    step_payload, compaction = result.payload, result.label
                    lowered = fit and fit_output(step_payload, real_context, stats.ratio(step_model), most) or lowered
            if cfg().context_check and (over := too_long(step_payload, context)):
                scale = real_context / context if context and real_context else 1  # reported in the provider's units
                too_long_for = too_long_for or (
                    round(over[0] * scale),
                    real_context,
                    step_model,
                    requested_output(step_payload),
                )
                if "context" in triggers:
                    continue  # try a model with a bigger context
                break
            unchanged = i == 0 and not alias and not param_changes and not pin and not strip_usage
            unchanged = unchanged and compaction is None and not lowered and not prompt_changed
            step_body = body if unchanged else json.dumps(step_payload).encode()
            estimate = estimate_prompt_tokens(step_payload)
            made = Step(step_model, step_candidates, step_body, compaction, estimate)
            if i == 0 and fast_first and any(synthetic_upstream(c.upstream_id) for c in step_candidates):
                steps.append(dataclasses.replace(made, fast=True))  # then the same model as it is, if refused
            steps.append(made)
        if not steps:
            if hop is not None and ("context" in triggers or not too_long_for):  # none of its own can take it
                return await forward(hop, parent, place)
            if too_long_for:
                estimate, context, _, output = too_long_for
                return refused(
                    Response(overflow_body(asked or "", context, estimate + output), 400, media_type="application/json")
                )
            return refused(error_response(f"no usable upstream for '{asked}' right now", 503, "no_upstream"))
        if path == "embeddings":  # their own slots where the provider limits them separately
            steps = [dataclasses.replace(s, candidates=embedding_slots(s.candidates)) for s in steps]
        candidates, body = steps[0].candidates, steps[0].body
        if steps[0].model != target_model:
            target_model, alias_used = steps[0].model, True
        else:
            alias_used = bool(alias)

        lane = request_lane(request_headers, client)
        auto_tags = "opencode" if "x-opencode-session-id" in request_headers else None  # any opencode version
        tags = parse_tags(client.policy.tags, request_headers.get("x-queuerouter-tags"), auto_tags)
        rkey = run_key(request_headers, client.name, session)
        run = runs.get(rkey) if rkey else None
        if run is not None and not via:  # a forwarded request was counted where the app's arrived
            policy = client.policy
            max_tokens = policy.run_max_tokens
            header_budget = request_headers.get("x-queuerouter-run-budget-tokens", "")
            if header_budget.isdecimal():  # a client may lower its own budget, never raise it
                max_tokens = min(int(header_budget), max_tokens) if max_tokens else int(header_budget)
            if reason := runs.over_budget(run, max_tokens, policy.run_max_requests, policy.run_max_minutes):
                log.warning(json.dumps({"event": "run_budget_exceeded", "client": client.name, "reason": reason}))
                return refused(error_response(f"Run budget exceeded: {reason}.", 429, "run_budget_exceeded"))
            repeats = runs.note_request(run, request_fingerprint(payload))
            if policy.loop_threshold and repeats >= policy.loop_threshold:
                log.warning(
                    json.dumps({"event": "loop_detected", "client": client.name, "repeats": repeats, "run": rkey})
                )
                if policy.loop_action == "reject":
                    return refused(
                        error_response(
                            f"The same request was sent {repeats} times in 5 minutes; this looks like a loop.",
                            429,
                            "loop_detected",
                        )
                    )
        position = queue.predict_position(client.name, lane, session)
        rlog = RequestLog(request_id, "POST", f"/v1/{path}", client_ip(request, bootstrap.trusted_proxies))
        if cfg().otel_endpoint:  # tracing: continue the caller's trace, hand ours to the provider
            trace = tracing.start(request_headers.get("traceparent"))
            rlog.fields["trace"] = trace
            request_headers = {**request_headers, "traceparent": trace["upstream_traceparent"]}
        rlog.fields.update(
            client=client.name,
            user_agent=(request_headers.get("user-agent") or "")[:300] or None,
            client_headers=client_identity(request_headers, payload),
            role=(request_headers.get("x-queuerouter-role") or "")[:80] or None,
            parent=parent or (request_headers.get("x-queuerouter-parent") or "")[:40] or None,
            priority=LANE_NAMES[lane],
            session=session and session[:8],
            position=position,
            model=via[0] if via else model,  # forwarded: still the name the app asked for
            alias=MADE_FOR.get() if internal else None,  # QueueRouter's own call: the request it works for
            via=" → ".join((*via, alias.name))[:300] if via and alias else None,
            target_model=target_model if alias_used else None,
            compaction=steps[0].compaction,
            estimate=steps[0].estimate,
            tags=",".join(tags) or None,
            run=rkey[:80] if rkey else None,
            stream=isinstance(payload, dict) and payload.get("stream") is True,
            edits=edit_outcome.summary() if edit_outcome else None,
        )
        rlog.edit_detail = edit_outcome.detail if edit_outcome else None
        keep_content = client.policy.logs_content(time.time())
        hints = {
            "X-Request-Id": request_id,
            "X-QueueRouter-Queue-Depth": str(queue.queued),
            "X-QueueRouter-Position": str(position),
            "X-QueueRouter-Est-Wait-Ms": str(estimate_wait_ms(position)),
            "X-QueueRouter-Slots": f"{queue.active}/{queue.max_concurrency}",
        }
        if keep_content:
            hints["X-QueueRouter-Logging"] = "on"  # never secret: the client is told
        if steps[0].compaction:
            hints["X-QueueRouter-Compacted"] = steps[0].compaction
        adm = Admission(
            request_id,
            client.name,
            lane,
            session,
            candidates,
            "POST",
            path,
            request.url.query if query is None else query,
            request_headers,
            body,
            rlog,
            hints,
            client.policy,
            time.monotonic() + client.policy.total_timeout_s if client.policy.total_timeout_s else None,
            tuple(steps),
            triggers,
            run,
            log_request=body if keep_content else None,
            strip_usage=strip_usage,
            place=place if place is not None else [],  # forwarded: where the app's request queued
            check=check,
            hop=hop,
            forward=forward,
            raw=raw,
            # not QueueRouter's own calls: a council passes a member's answer on, and its cost isn't that one call's
            priced=not internal and not raw and path in ("chat/completions", "completions"),
        )
        if rlog.fields["stream"]:
            return StreamingResponse(
                stream_flow(adm),
                media_type="text/event-stream",
                headers={**hints, "Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return await run_until_disconnect(request, nonstream_flow(adm))

    # -- non-streaming -------------------------------------------------------------------

    async def run_until_disconnect(request: Request, work) -> Response:
        """Run ``work`` but cancel it (freeing its slot) if the client goes away."""
        task = asyncio.ensure_future(work)
        while True:
            try:
                done, _ = await asyncio.wait({task}, timeout=1.0)
            except asyncio.CancelledError:  # whoever waits for it gave up (e.g. an abandoned council)
                task.cancel()
                raise
            if done:
                return task.result()
            if await request.is_disconnected():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                return Response(status_code=499)

    async def nonstream_flow(adm: Admission) -> Response:
        rlog = adm.rlog
        inflight[adm.request_id] = rlog  # shown live (dashboard, Requests > Now) until it finishes
        outcome, status = "error", 500
        remaining = adm.deadline - time.monotonic() if adm.deadline else None
        try:
            async with asyncio.timeout(remaining), contextlib.aclosing(chained(adm)) as events:
                async for event in events:
                    if isinstance(event, Backoff):
                        note_backoff(rlog, event)
                        await asyncio.sleep(event.delay)
                    elif event is None:
                        outcome, status = "timeout", 504
                        return error_response("timed out waiting in queue", 504, "queue_timeout")
                    elif isinstance(event, Failed):
                        status = event.status
                        rlog.fields["error"] = event.message[:500]
                        return error_response(event.message, event.status, event.kind)
                    elif isinstance(event, Forward) and adm.forward is not None:  # the alias after its models answers
                        forwarded = await adm.forward(event.hop, adm.request_id, adm.place)
                        outcome, status = "forwarded", forwarded.status_code
                        return forwarded
                    elif isinstance(event, Got):
                        response = event.response
                        try:
                            content = await response.aread()
                        finally:
                            await response.aclose()
                        status = response.status_code
                        outcome = "done" if status < 400 else "error"
                        if status >= 400:
                            note_error(rlog, status, content, event.target)
                        rlog.fields["ttft_ms"] = round((time.monotonic() - rlog.started) * 1000)
                        if adm.log_request is not None:
                            rlog.content = (adm.log_request, content)
                        verdict = None
                        if status < 400 and cfg().structured_repair:
                            content, verdict = repair_structured(adm, content)
                        if status < 400 and adm.priced:
                            content = costs_mod.with_cost(content, answer_cost(rlog, event.target))
                        if status < 400:
                            prompt, completion, cached, written = usage_from_body(content)
                            rlog.fields.update(
                                prompt_tokens=prompt,
                                completion_tokens=completion,
                                cached_tokens=cached,
                                cache_write_tokens=written,
                                finish_reason=finish_reason_from_body(content),
                            )
                            if adm.path in media_mod.IMAGE_PATHS:  # priced per image (its usage.cost), not per token
                                rlog.fields["media_cost"] = media_mod.cost_of(content)
                                rlog.fields["images"], rlog.fields["media_units"] = media_mod.image_units(content)
                            elif adm.path in (media_mod.SPEECH_PATH, media_mod.TRANSCRIBE_PATH):  # said in its headers
                                rlog.fields.update(media_mod.units_of(response.headers))
                        headers = response_headers(response.headers)
                        headers.update(adm.hints)
                        headers["X-Queue-Wait-Ms"] = str(rlog.fields["queue_ms"])
                        headers["X-QueueRouter-Model"] = header_value(
                            rlog.fields["target_model"] or rlog.fields["model"] or ""
                        )
                        if verdict:
                            headers["X-QueueRouter-Structured"] = verdict
                        return Response(content, status, headers=headers)
            return error_response("no response", 502, "upstream_error")
        except TimeoutError:
            outcome, status = "timeout", 504
            return error_response("request exceeded this key's total time limit", 504, "request_timeout")
        except httpx.HTTPError as exc:
            status = 502
            return error_response(f"upstream error: {type(exc).__name__}", 502, "upstream_error")
        except asyncio.CancelledError:
            outcome, status = "cancelled", 499
            rlog.fields["stopped"] = stopped_at(rlog.fields)
            raise
        finally:
            started = _granted_at(rlog)
            upstream_ms = round((time.monotonic() - started) * 1000) if started else None
            rlog.finish(stats, outcome=outcome, status=status, upstream_ms=upstream_ms)
            limiter.record_tokens(
                adm.client, (rlog.fields["prompt_tokens"] or 0) + (rlog.fields["completion_tokens"] or 0)
            )
            if adm.run is not None:
                runs.note_tokens(adm.run, (rlog.fields["prompt_tokens"] or 0) + (rlog.fields["completion_tokens"] or 0))

    # -- streaming -----------------------------------------------------------------------

    async def passed_on(response: Response, model: str) -> AsyncIterator[bytes]:
        """Another request's answer (forwarded to another alias) as this stream's: its chunks as they come (closed
        with us, so an app going away frees its slot at once), or its error or whole answer as events."""
        if isinstance(response, StreamingResponse):
            async with contextlib.aclosing(response.body_iterator) as chunks:
                async for chunk in chunks:
                    yield chunk if isinstance(chunk, bytes) else chunk.encode()
        elif response.status_code >= 400:
            yield b"data: " + bytes(response.body).replace(b"\n", b" ") + b"\n\n"
        else:
            yield council_mod.as_stream(bytes(response.body), model)

    async def stream_flow(adm: Admission) -> AsyncIterator[bytes]:
        rlog = adm.rlog
        inflight[adm.request_id] = rlog  # only once the stream is read: an unread one never shows
        outcome, status = "error", 200
        response = None
        sniffer = UsageSniffer()
        held_back = UsageChunkFilter() if adm.strip_usage else None
        priced: costs_mod.CostWriter | None = None  # the usage an app asked for says what the answer cost
        captured = bytearray() if adm.log_request is not None else None
        end = AnswerEnd()  # the answer's end waits for the usage right behind it (app/upstream.py)

        def to_app(chunk: bytes, last: bool = False) -> bytes:
            """What of ``chunk`` goes to the app: without QueueRouter's own usage chunk, if it asked for it, else
            with the cost in the usage. The first of the answer that does is the request's time to first byte (an
            end held for its usage counts when it goes). ``last``: nothing follows, so a line the cost waited for
            the end of goes too."""
            chunk = held_back.feed(chunk) if held_back is not None and chunk else chunk
            if priced is not None:
                chunk = (priced.feed(chunk) if chunk else b"") + (priced.flush() if last else b"")
            if chunk and rlog.fields["ttft_ms"] is None:
                rlog.fields["ttft_ms"] = round((time.monotonic() - rlog.started) * 1000)
            return chunk

        def idle() -> float:  # while the end waits, a tick also comes when its wait is up (then it goes on)
            if end.holding:
                return max(0.01, min(keepalive_s(), end.left(time.monotonic())))
            return keepalive_s()

        try:
            async with contextlib.aclosing(chained(adm)) as events:
                async for event in events:
                    if isinstance(event, FellBack):
                        yield f": {event.from_model} {one_line(event.reason)}; trying {event.to_model}\n\n".encode()
                    elif isinstance(event, Checking):  # the answer is held back: show the stream is alive
                        yield f": {one_line(event.note)}\n\n".encode() if event.note else KEEPALIVE
                    elif isinstance(event, Queued):
                        note = (
                            f": queued id={adm.request_id} position={event.position} "
                            f"est_wait_ms={estimate_wait_ms(event.position)}\n\n"
                        )
                        yield note.encode()
                    elif isinstance(event, Waiting):
                        yield f": queued position={event.position} waited={int(event.waited_s)}s\n\n".encode()
                    elif isinstance(event, Backoff):
                        note_backoff(rlog, event)
                        yield f": {one_line(event.reason)}, retry {event.attempt} in {event.delay:.0f}s\n\n".encode()
                        deadline = time.monotonic() + event.delay
                        while (remaining := deadline - time.monotonic()) > 0:
                            await asyncio.sleep(min(remaining, keepalive_s()))
                            if deadline - time.monotonic() > 0:
                                yield b": waiting to retry\n\n"
                    elif event is None:
                        outcome, status = "timeout", 504
                        yield sse_error("timed out waiting in queue", 504, "queue_timeout")
                        return
                    elif isinstance(event, Failed):
                        status = event.status
                        rlog.fields["error"] = event.message[:500]
                        yield sse_error(event.message, event.status, event.kind)
                        return
                    elif isinstance(event, Forward) and adm.forward is not None:  # the alias after its models answers
                        forwarded = await adm.forward(event.hop, adm.request_id, adm.place)
                        outcome, status = "forwarded", forwarded.status_code  # its own row says how it ends
                        async for chunk in passed_on(forwarded, event.hop.alias):
                            yield chunk
                        return
                    elif isinstance(event, Got):
                        response = event.response
                        status = response.status_code
                        if status != 200:
                            content = await response.aread()
                            note_error(rlog, status, content, event.target)
                            try:
                                message = json.loads(content)["error"]["message"]
                            except (ValueError, KeyError, TypeError):
                                message = content.decode(errors="replace")[:500] or f"upstream returned HTTP {status}"
                            yield sse_error(message, status)
                            return
                        # a provider can be silent for minutes (a long prompt, a model thinking in a way that isn't
                        # passed on): keep-alives between events keep apps and proxies from giving up on the stream
                        sse = response.headers.get("content-type", "").startswith("text/event-stream")
                        if sse and adm.priced and held_back is None:
                            priced = costs_mod.CostWriter(answer_cost(rlog, event.target))
                        between = True  # what the app got so far ends with a whole event
                        unfed = None  # an answer held back for its check was timed as it came: not again now
                        if (timed := getattr(response, "sniffer", None)) is not None:
                            sniffer, unfed = timed, response.prefix
                        try:
                            async with contextlib.aclosing(
                                within(response.aiter_bytes(), adm.deadline, idle if sse else None)
                            ) as chunks:
                                async for chunk in chunks:
                                    if chunk:
                                        if chunk is unfed:
                                            unfed = None
                                        else:
                                            sniffer.feed(chunk, time.monotonic())
                                        if captured is not None and len(captured) < CONTENT_CAPTURE_MAX:
                                            captured += chunk
                                        if sse:
                                            chunk = end.take(chunk, sniffer, time.monotonic())
                                    elif end.holding and not end.left(now := time.monotonic()):
                                        chunk = end.release(now)  # nothing came soon after the end: it goes as it is
                                    else:
                                        if between:
                                            yield KEEPALIVE
                                        continue
                                    if chunk := to_app(chunk):
                                        between = chunk.endswith((b"\n\n", b"\r\n\r\n"))
                                        yield chunk
                                    if adm.expired():
                                        outcome, status = "timeout", 504
                                        if rest := to_app(end.release(), True):
                                            yield rest
                                        yield MID_STREAM + sse_error(
                                            "request exceeded this key's total time limit", 504, "request_timeout"
                                        )
                                        return
                        except httpx.HTTPError as exc:
                            status = 502
                            if rest := to_app(end.release(), True):  # the end the provider sent goes before the error
                                yield rest
                            yield MID_STREAM + sse_error(f"upstream stream interrupted: {type(exc).__name__}", 502)
                            return
                        except TimeoutError:  # the stream stalled past the key's total time limit
                            outcome, status = "timeout", 504
                            if rest := to_app(end.release(), True):
                                yield rest
                            yield MID_STREAM + sse_error(
                                "request exceeded this key's total time limit", 504, "request_timeout"
                            )
                            return
                        if rest := to_app(end.release(), True):  # a stream that ended while its end waited
                            yield rest
                        if held_back is not None and (rest := held_back.flush()):
                            yield rest
                        outcome = "done"
                        return
        except (asyncio.CancelledError, GeneratorExit):
            # Client disconnected: Starlette cancels us, or the generator is closed. An app that had the whole
            # answer (its end goes once the usage behind it was read) and left before the stream's last bytes, as
            # many do, got what it asked for: the request is done, with its tokens, not cancelled. A forwarded
            # request's own row says how it ended; a time-out or an error already sent stays as it is.
            if outcome == "error" and status == 200:
                if response is not None and end.had_end(sniffer):
                    outcome = "done"
                else:
                    outcome = "cancelled"
                    answered = end.holding or (sniffer.finish_reason is not None and not end.went_on(sniffer))
                    rlog.fields["stopped"] = stopped_at(rlog.fields, answered)
            raise
        except httpx.HTTPError as exc:  # reading an error body or the stream's start, before any of it was sent
            status = 502
            rlog.fields["error"] = rlog.fields["error"] or f"{type(exc).__name__} reading the upstream's answer"
            yield sse_error(f"upstream error: {type(exc).__name__}", 502)
        finally:
            if captured is not None:
                rlog.content = (adm.log_request or b"", bytes(captured))
            if response is not None:
                await response.aclose()
            started = _granted_at(rlog)
            upstream_ms = round((time.monotonic() - started) * 1000) if started else None
            rlog.finish(
                stats,
                outcome=outcome,
                status=status,
                upstream_ms=upstream_ms,
                prompt_tokens=sniffer.prompt_tokens,
                completion_tokens=sniffer.completion_tokens,
                cached_tokens=sniffer.cached_tokens,
                cache_write_tokens=sniffer.cache_write_tokens,
                finish_reason=sniffer.finish_reason,
                **(sniffer.timings(rlog.sent_at) if response is not None and status == 200 else {}),
            )
            limiter.record_tokens(adm.client, (sniffer.prompt_tokens or 0) + (sniffer.completion_tokens or 0))
            if adm.run is not None:
                runs.note_tokens(adm.run, (sniffer.prompt_tokens or 0) + (sniffer.completion_tokens or 0))

    return app


CONTEXT_FIELDS = (
    "context_length",
    "max_model_len",
    "max_context_length",
    "context_window",  # Groq
    "max_input_tokens",
    "max_output_tokens",
    "max_tokens",
)


@functools.lru_cache(maxsize=256)
def rules_of(text: str) -> dict:
    """Parsed parameter rules (validated when saved; anything unreadable counts as none)."""
    try:
        return parse_rules(text)
    except ValueError:
        return {}


def alias_entry(alias, target: dict | None) -> dict:
    """A /v1/models entry for an alias, with the target's context-size fields so apps size prompts right; not
    the target itself."""
    entry = {"id": alias.name, "object": "model", "created": 0, "owned_by": "queuerouter"}
    for key in CONTEXT_FIELDS:
        if target and key in target:
            entry[key] = target[key]
    if alias.virtual_context:  # compaction makes conversations up to this size fit the real model
        for key in [k for k in CONTEXT_FIELDS if k in entry]:
            del entry[key]
        entry["context_length"] = alias.virtual_context
    entry["queuerouter"] = {"type": "alias"}
    return entry


def thinks(entry: dict, thinking: thinking_mod.Thinking | None) -> dict:
    """A /v1/models entry that says its model can think, where QueueRouter knows levels for it (yours, its provider's
    list, the reference): ``reasoning`` and ``supports_reasoning`` true, the fields some apps read and nothing else
    (oh-my-pi sends no level to a model without them: Meridian's list has neither). A provider's own value stays."""
    if thinking is None or all(value == "none" for _, value in thinking.variants):
        return entry
    flags = {key: True for key in ("reasoning", "supports_reasoning") if key not in entry}
    return {**entry, **flags} if flags else entry


def own_entry(public: str, entry: dict, thinking: thinking_mod.Thinking | None, images: bool) -> dict:
    """QueueRouter's /v1/models entry for a model with a custom name: its sizes, thinking levels and whether it
    reads images, in OpenRouter's well-known form, and nothing else of the provider's (its owner, its own names)."""
    created = entry.get("created")
    own = {
        "id": public,
        "object": "model",
        "created": created if isinstance(created, int) else 0,
        "owned_by": "queuerouter",
    }
    own.update({key: entry[key] for key in CONTEXT_FIELDS if key in entry})
    if thinking is not None:
        reasoning = {"supported_efforts": list(dict.fromkeys(value for _, value in thinking.variants))}
        if thinking.default:
            reasoning["default_effort"] = thinking.default
        own["reasoning"] = reasoning
    own["architecture"] = {"input_modalities": ["text", "image"] if images else ["text"]}
    own["queuerouter"] = {"type": "model"}
    return own


async def within(
    chunks: AsyncIterator[bytes], deadline: float | None, idle: float | Callable[[], float] | None = None
) -> AsyncIterator[bytes]:
    """``chunks`` until the monotonic ``deadline`` (None: no limit); TimeoutError once it passes, also while a
    stalled provider sends nothing (checking only between chunks would wait for its read timeout). With ``idle``
    (seconds, or a function giving them, asked before each wait), an empty chunk whenever nothing came for that
    long: the caller's cue for a keep-alive. The read in progress goes on meanwhile."""
    iterator = chunks.__aiter__()
    pending: asyncio.Future | None = None
    try:
        while True:
            if pending is None:
                pending = asyncio.ensure_future(anext(iterator, None))
            wait = idle() if callable(idle) else idle
            limits = [wait] if wait else []
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                limits.append(remaining)
            done, _ = await asyncio.wait({pending}, timeout=min(limits) if limits else None)
            if not done:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError
                yield b""
                continue
            chunk, pending = pending.result(), None
            if chunk is None:
                return
            yield chunk
    finally:
        if pending is not None and not pending.done():
            pending.cancel()
        elif pending is not None and not pending.cancelled():
            pending.exception()  # seen, so it isn't reported as never retrieved


def _granted_at(rlog: RequestLog) -> float | None:
    """When the request first got a slot (start time + queue wait), if it did."""
    if rlog.fields["queue_ms"] is None:
        return None
    return rlog.started + rlog.fields["queue_ms"] / 1000


def build_app() -> FastAPI:
    """Entry point for uvicorn (``--factory``)."""
    try:
        return create_app(Bootstrap.from_env(), seed=Settings.from_env())
    except DataDirError as exc:  # a configuration problem, not a bug: no traceback
        print(f"QueueRouter cannot start: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(78) from None  # EX_CONFIG


def repair_structured(adm: Admission, content: bytes) -> tuple[bytes, str | None]:
    """Fix broken JSON in a JSON-mode reply or tool-call arguments (see app/structured.py)."""
    if b"response_format" not in adm.body and b"tool_calls" not in content:
        return content, None
    try:
        request, reply = json.loads(adm.body), json.loads(content)
    except ValueError:
        return content, None
    if not isinstance(request, dict) or not isinstance(reply, dict):
        return content, None
    verdict = structured.repair_reply(request, reply)
    if verdict:
        adm.rlog.fields["structured"] = verdict
    if verdict == "repaired":
        return json.dumps(reply, ensure_ascii=False).encode(), verdict
    return content, verdict


def requested_size(body: bytes) -> int:
    """The answer size a JSON request body asks for (0: none)."""
    try:
        payload = json.loads(body) if body else None
    except ValueError:
        return 0
    return requested_output(payload) if isinstance(payload, dict) else 0


def lowered_output(body: bytes, most: int) -> tuple[bytes, int] | None:
    """``body`` asking for an answer of at most ``most`` tokens, and what it asked for; None when it asked no more."""
    try:
        payload = json.loads(body) if body else None
    except ValueError:
        return None
    if not isinstance(payload, dict) or (asked := requested_output(payload)) <= most:
        return None
    for key in ("max_completion_tokens", "max_tokens"):
        if isinstance(payload.get(key), int) and payload[key] > most:
            payload[key] = most
    return json.dumps(payload).encode(), asked


def body_model(body: bytes) -> str:
    """The ``model`` of a JSON request body ("" when there is none)."""
    try:
        payload = json.loads(body) if body else None
    except ValueError:
        return ""
    model = payload.get("model") if isinstance(payload, dict) else None
    return model if isinstance(model, str) else ""


def watch_stop_signals(app: FastAPI) -> None:
    """Note when we're asked to stop (docker stop / Ctrl-C), so endless streams such as the
    admin's live dashboard end at once instead of holding up the shutdown until Docker kills us.
    Uvicorn's own handler still runs afterwards."""
    app.state.stopping = False
    for sig in (signal.SIGTERM, signal.SIGINT):
        previous = signal.getsignal(sig)
        if not callable(previous):
            continue

        def handler(signum, frame, previous=previous):
            app.state.stopping = True
            previous(signum, frame)

        try:
            signal.signal(sig, handler)
        except ValueError:  # not the main thread (e.g. tests): nothing to watch
            return
