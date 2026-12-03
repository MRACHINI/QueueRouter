"""The voices of Qwen Cloud's speech models (DESIGN.md, v0.91.0), for ``list_voices`` on /mcp/media and
GET /v1/audio/voices. Qwen has no API that lists them: they are on a page of its documentation, one section per model
(a voice only works with the model it belongs to), with the 500+ "base" voices of some models in a spreadsheet each.
QueueRouter ships a copy read from there (app/voices_qwen.json) and reads the page and the spreadsheets again every
few days (``voices_refresh_days``), keeping what it has when a read fails or comes back much smaller.

A voice: {"id" (what ``voice`` is set to), "name", "gender", "age", "language", "accent", "style", "uses", "group",
"preview" (a sample to listen to)}; only what the page states.
"""

from __future__ import annotations

import asyncio
import html
import io
import json
import logging
import os
import re
import time
import zipfile

import httpx

log = logging.getLogger("queuerouter")

SOURCE = "https://docs.qwencloud.com/developer-guides/speech/voice-list/qwen-audio-tts"
PAGE_URL = f"{SOURCE}.md"  # the page as Markdown, with its tables as HTML
BUNDLED = os.path.join(os.path.dirname(__file__), "voices_qwen.json")
MAX_PAGE_BYTES = 5_000_000
MAX_SHEET_BYTES = 5_000_000  # a spreadsheet as downloaded...
MAX_SHEET_XML = 30_000_000  # ...and its sheet unpacked
MIN_KEPT = 0.5  # a read with fewer than this share of the voices known is taken for a broken page, not a real change
BASE_GROUP = "Base voices"  # a model's extra voices, from its spreadsheet
SYSTEM_GROUP = "System voices"  # those of a section without tabs
FIELDS = ("name", "gender", "age", "language", "accent", "style", "uses", "group", "preview")

_HEADING = re.compile(r"^(#{2,3}) +(.+?)\s*$", re.M)
_MODEL = re.compile(r"[a-z0-9][a-z0-9.\-]*[a-z0-9]")
# in a model's section, in order: a tab of voices (not the tabs of samples inside a row), a table's head, a row
_TOKEN = re.compile(r'^ {0,2}<Tab title="([^"]+)">|<thead>(.*?)</thead>|<tr\b[^>]*>(.*?)</tr>', re.S | re.M)
_CELL = re.compile(r"<td([^>]*)>(.*?)</td>", re.S)
_LABELLED = re.compile(r"^([A-Za-z][A-Za-z ]{1,24}?)\s*:\s*(.+)$")
_SHEET_LINK = re.compile(r"`([a-z0-9][a-z0-9.\-]*)` base voice list[^\[\n]*\[[^\]]*\]\((https://[^)\s]+\.xlsx)\)")
_COLUMNS = {  # a table's column, by its heading -> the field it fills
    "gender": "gender",
    "language": "language",
    "accent": "accent",
    "voice characteristics": "style",
    "use cases": "uses",
    "use case": "uses",
}
_LABELS = {  # a line of the voice's own cell ("Gender: Female") -> the field it fills
    "name": "name",
    "voice name": "name",
    "gender": "gender",
    "age": "age",
    "language": "language",
    "characteristic": "style",
}
_SHEET_COLUMNS = {  # the spreadsheet's columns
    "name": "name",
    "voice parameter": "id",
    "gender": "gender",
    "age": "age",
    "voice quality": "style",
    "applicable scenario": "uses",
    "language": "language",
}


def _text(cell: str) -> str:
    """A table cell's text, a line per paragraph: without its sample players, its tags and Markdown's marks."""
    cell = re.sub(r"<audio.*?</audio>", "", cell, flags=re.S)
    cell = re.sub(r"</p>|<br\s*/?>", "\n", cell)
    cell = re.sub(r"<[^>]+>", "", cell).replace("\\_", "_").replace("**", "").replace("`", "")
    lines = (" ".join(line.split()) for line in html.unescape(cell).splitlines())
    return "\n".join(line for line in lines if line)


def _voice(headers: list[str], cells: list[str], row: str, group: str) -> dict | None:
    """A table row as a voice, or None when it names none (no "Voice ID" / "Voice parameter" line)."""
    labels: dict[str, str] = {}
    for cell in cells:
        found = {m[1].lower(): m[2] for line in cell.splitlines() if (m := _LABELLED.match(line))}
        if "voice id" in found or "voice parameter" in found:
            labels = found
            break
    voice_id = (labels.get("voice id") or labels.get("voice parameter") or "").strip()
    if not voice_id or " " in voice_id:
        return None
    voice = {"id": voice_id}
    for label, field in _LABELS.items():
        if labels.get(label):
            voice.setdefault(field, labels[label])
    local = labels.get("local name")
    if local and voice.get("name") and local != voice["name"]:
        voice["name"] = f"{voice['name']} ({local})"
    for header, cell in zip(headers, cells, strict=False):
        field = _COLUMNS.get(header)
        if field and cell and not _LABELLED.match(cell.splitlines()[0]):
            voice.setdefault(field, " ".join(cell.split()))
    if "language" not in voice:  # a tab of "Premium English voices" says it for all of its rows
        spoken = next((name for name in ("English", "Chinese") if name.lower() in group.lower()), None)
        if spoken:
            voice["language"] = spoken
    if group:
        voice["group"] = group
    if sample := re.search(r'<source src="(https://[^"]+)"', row):
        voice["preview"] = sample[1]
    return voice


def _section(body: str) -> list[dict]:
    """The voices of one model's section, in the page's order."""
    voices: dict[str, dict] = {}
    group, headers = "", []
    spans = [0, ""]  # rows the first column's cell still covers (rowSpan), and its text
    for token in _TOKEN.finditer(body):
        tab, head, row = token.groups()
        if tab is not None:
            group = html.unescape(tab)
        elif head is not None:
            headers = [_text(h).lower() for h in re.findall(r"<th[^>]*>(.*?)</th>", head, re.S)]
            spans = [0, ""]
        elif row is not None:
            found = _CELL.findall(row)
            cells = [_text(cell) for _, cell in found]
            if spans[0] > 0 and len(cells) < len(headers):
                cells.insert(0, spans[1])
                spans[0] -= 1
            elif found and (span := re.search(r"rowSpan=\{(\d+)\}", found[0][0])):
                spans = [int(span[1]) - 1, cells[0]]
            voice = _voice(headers, cells, row, group)
            if voice:
                voices.setdefault(voice["id"], voice)
    return list(voices.values())


def parse_page(markdown: str) -> tuple[dict[str, list[dict]], dict[str, str]]:
    """({model: its voices}, {model: its spreadsheet of base voices}) from Qwen's voice page: a section per model
    (a level-3 heading that is a model's ID), each with tables of voices."""
    headings = list(_HEADING.finditer(markdown))
    models: dict[str, list[dict]] = {}
    for i, heading in enumerate(headings):
        title = heading[2].strip().strip("`")
        if heading[1] != "###" or not _MODEL.fullmatch(title):
            continue
        end = headings[i + 1].start() if i + 1 < len(headings) else len(markdown)
        if voices := _section(markdown[heading.end() : end]):
            models[title] = [{**voice, "group": voice.get("group") or SYSTEM_GROUP} for voice in voices]
    return models, dict(_SHEET_LINK.findall(markdown))


def sheet_rows(data: bytes) -> list[list[str]]:
    """The rows of a spreadsheet's first sheet (.xlsx: a zip of XML), cells as text. Read with patterns, not an XML
    parser: the file comes from outside, and only plain cells are wanted."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        sizes = {info.filename: info.file_size for info in archive.infolist()}
        sheets = sorted(n for n in sizes if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
        if not sheets or sizes[sheets[0]] > MAX_SHEET_XML or sizes.get("xl/sharedStrings.xml", 0) > MAX_SHEET_XML:
            raise ValueError("no sheet, or one too big")
        shared: list[str] = []
        if "xl/sharedStrings.xml" in sizes:
            strings = archive.read("xl/sharedStrings.xml").decode("utf-8", "replace")
            shared = [_said(item) for item in re.findall(r"<si\b[^>]*>(.*?)</si>", strings, re.S)]
        sheet = archive.read(sheets[0]).decode("utf-8", "replace")
    rows = []
    for row in re.findall(r"<row\b[^>]*>(.*?)</row>", sheet, re.S):
        cells: dict[int, str] = {}
        for attrs, inner in re.findall(r"<c\b([^>]*?)(?:/>|>(.*?)</c>)", row, re.S):
            column = re.search(r'\br="([A-Z]+)\d+"', attrs)
            if not column:
                continue
            value = _said(inner)
            if 't="s"' in attrs:  # an index into the shared strings
                value = shared[int(value)] if value.isdigit() and int(value) < len(shared) else ""
            index = 0
            for letter in column[1]:
                index = index * 26 + ord(letter) - 64
            cells[index - 1] = value.strip()
        rows.append([cells.get(i, "") for i in range(max(cells) + 1)] if cells else [])
    return rows


def _said(xml: str) -> str:
    """The text in a cell's or a shared string's XML: its <t> pieces, else its <v>."""
    pieces = re.findall(r"<t\b[^>]*>(.*?)</t>", xml, re.S) or re.findall(r"<v\b[^>]*>(.*?)</v>", xml, re.S)
    return html.unescape("".join(pieces))


def parse_sheet(data: bytes) -> list[dict]:
    """A model's base voices from its spreadsheet: a row per voice under a row of headings."""
    rows = sheet_rows(data)
    if not rows:
        return []
    columns = [_SHEET_COLUMNS.get(heading.strip().lower()) for heading in rows[0]]
    voices: dict[str, dict] = {}
    for row in rows[1:]:
        voice = {field: value for field, value in zip(columns, row, strict=False) if field and value}
        if voice.get("id") and " " not in voice["id"]:
            voices.setdefault(voice["id"], {**voice, "group": BASE_GROUP})
    return list(voices.values())


def matching(voices: list[dict], language: str = "", gender: str = "", search: str = "", group: str = "") -> list[dict]:
    """The voices that fit: ``language`` and ``group`` anywhere in theirs, ``gender`` as it starts, every word of
    ``search`` somewhere in the voice (its ID, name, style, uses, accent). Case doesn't matter."""
    language, gender, group = language.strip().lower(), gender.strip().lower(), group.strip().lower()
    words = search.lower().split()

    def fits(voice: dict) -> bool:
        if language and language not in f"{voice.get('language', '')} {voice.get('accent', '')}".lower():
            return False
        if gender and not str(voice.get("gender", "")).lower().startswith(gender):
            return False
        if group and group not in str(voice.get("group", "")).lower():
            return False
        if words:
            everything = " ".join(str(voice.get(k, "")) for k in ("id", "name", "style", "uses", "accent")).lower()
            return all(word in everything for word in words)
        return True

    return [voice for voice in voices if fits(voice)]


def line(voice: dict) -> str:
    """A voice in one line, for a tool's answer: its ID first (what ``voice`` is set to)."""
    who = ", ".join(str(voice[k]) for k in ("gender", "age", "language", "accent") if voice.get(k))
    what = "; ".join(str(voice[k]) for k in ("style", "uses") if voice.get(k))
    said = f"{voice['id']}: {voice.get('name') or voice['id']}"
    said += f" ({who})" if who else ""
    said += f". {what}" if what else ""
    return said + (f". Sample: {voice['preview']}" if voice.get("preview") else "")


class Voices:
    """The voices known, per model, and when they were read."""

    def __init__(self, path: str | None = None) -> None:
        self.path = path  # the copy read since (in the data directory)
        self.models: dict[str, list[dict]] = {}
        self.fetched_at = 0.0
        self.error = ""

    def load(self) -> None:
        """The copy that shipped, then the one read since when it's newer."""
        for path in (BUNDLED, self.path):
            if not path or not os.path.exists(path):
                continue
            try:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
                models, fetched_at = dict(data["models"]), float(data["fetched_at"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                log.warning(json.dumps({"event": "voices_unreadable", "file": path, "error": repr(exc)[:200]}))
                continue
            if fetched_at > self.fetched_at:
                self.models, self.fetched_at = models, fetched_at

    @property
    def count(self) -> int:
        return sum(len(voices) for voices in self.models.values())

    def stale(self, days: int) -> bool:
        return days > 0 and time.time() - self.fetched_at > days * 86_400

    def of(self, model: str | None) -> list[dict] | None:
        """A model's voices, None when none are known for it."""
        return self.models.get(str(model or "").lower())

    def default(self, model: str | None) -> str | None:
        """The voice a model speaks with when none is named: the first of its list (its flagship)."""
        voices = self.of(model)
        return voices[0]["id"] if voices else None

    async def refresh(self, client: httpx.AsyncClient) -> bool:
        """Read Qwen's page and spreadsheets again. A model whose spreadsheet can't be had keeps the base voices
        known; a read that finds far fewer voices than are known is dropped."""
        try:
            page = await _fetch(client, PAGE_URL, MAX_PAGE_BYTES)
            models, sheets = parse_page(page.decode("utf-8", "replace"))
        except (httpx.HTTPError, ValueError) as exc:
            return self._failed(f"{type(exc).__name__}: {exc}"[:200])
        for model, url in sheets.items():
            try:
                base = parse_sheet(await _fetch(client, url, MAX_SHEET_BYTES))
            except (httpx.HTTPError, ValueError, zipfile.BadZipFile, KeyError) as exc:
                log.warning(json.dumps({"event": "voice_sheet_failed", "model": model, "error": repr(exc)[:200]}))
                base = []
            base = base or [v for v in self.models.get(model, []) if v.get("group") == BASE_GROUP]
            listed = {voice["id"] for voice in models.get(model, [])}
            models[model] = [*models.get(model, []), *(voice for voice in base if voice["id"] not in listed)]
        found = sum(len(voices) for voices in models.values())
        if not found or found < self.count * MIN_KEPT:
            return self._failed(f"the page gave {found} voices where {self.count} are known")
        self.models, self.fetched_at, self.error = models, time.time(), ""
        log.info(json.dumps({"event": "voices_refreshed", "models": len(models), "voices": found}))
        if self.path:
            try:
                await asyncio.to_thread(self._save)
            except OSError as exc:
                log.warning(json.dumps({"event": "voices_not_saved", "error": repr(exc)[:200]}))
        return True

    def _failed(self, why: str) -> bool:
        self.error = why
        log.warning(json.dumps({"event": "voices_refresh_failed", "error": why}))
        return False

    def _save(self) -> None:
        tmp = f"{self.path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(dumped(self.models, self.fetched_at))
        os.replace(tmp, self.path)


def dumped(models: dict[str, list[dict]], fetched_at: float) -> str:
    """The file both copies are kept as: a voice per line, so a new copy shows what changed."""
    parts = []
    for model in sorted(models):
        voices = ",\n".join(json.dumps(voice, ensure_ascii=False, separators=(",", ":")) for voice in models[model])
        parts.append(f"{json.dumps(model)}:[\n{voices}\n]")
    head = f'{{"source":{json.dumps(SOURCE)},"fetched_at":{round(fetched_at)},"models":{{\n'
    return head + ",\n".join(parts) + "\n}}\n"


async def _fetch(client: httpx.AsyncClient, url: str, limit: int) -> bytes:
    """What a public address gives, up to ``limit`` bytes (more is an error)."""
    got = bytearray()
    async with client.stream("GET", url, timeout=60, follow_redirects=True) as response:
        response.raise_for_status()
        async for chunk in response.aiter_bytes():
            got += chunk
            if len(got) > limit:
                raise ValueError(f"{url} is bigger than {limit} bytes")
    return bytes(got)
