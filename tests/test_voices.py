"""The voices of Qwen's speech models (app/voices.py): read from its documentation page and spreadsheets, kept per
model, read again every few days, and given by list_voices on /mcp/media and GET /v1/audio/voices."""

import io
import json
import time
import zipfile

import httpx

from app import media, voices
from tests.conftest import ACCESS_KEY
from tests.test_mcp import call
from tests.test_media import qwen

TTS = "qwen-audio-3.0-tts-plus"
TD = '<td style={{ verticalAlign: "top" }}>'
SHEET = "https://files.example/plus-base-voices-en.xlsx"

# Qwen's page as it is written: a section per model, tabs of voices, tables as HTML inside Markdown
PAGE = f"""
# Qwen-Audio-TTS voice list

## System voices

### qwen-audio-3.1-tts-flash

<Tabs>
  <Tab title="Premium English voices">
    <table>
      <thead>
        <tr>
          <th>**Voice information**</th><th>**Gender**</th><th>**Accent**</th><th>**Preview**</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          {TD}
            **Name**: Emily

            **Voice ID**: <code>Emily\\_v3.1</code>
          </td>
          {TD}Female</td>
          {TD}British female</td>
          {TD}
            <Tabs>
              <Tab title="Korean">
                <audio controls><source src="https://files.example/emily-ko.wav" type="audio/wav" /></audio>
              </Tab>
            </Tabs>
          </td>
        </tr>
      </tbody>
    </table>
  </Tab>
  <Tab title="Additional language voices">
    <table>
      <thead>
        <tr><th><strong>Voice information</strong></th><th><strong>Language</strong></th><th>Gender</th></tr>
      </thead>
      <tbody>
        <tr>
          {TD}
            **Voice name**: Zora

            **Local name**: Зора

            **voice parameter**: `qwen-audio-3.1-tts-flash-zora\\_bg`
          </td>
          {TD}Bulgarian</td>
          {TD}Male</td>
        </tr>
        <tr>{TD}A row that names no voice</td>{TD}-</td>{TD}-</td></tr>
      </tbody>
    </table>
  </Tab>
</Tabs>

### {TTS}

<table>
  <thead>
    <tr><th>**Use case**</th><th>**Voice details**</th><th>**Feature support**</th></tr>
  </thead>
  <tbody>
    <tr>
      <td rowSpan={{2}} style={{{{ verticalAlign: "top" }}}}><p>Social companionship (flagship voice)</p></td>
      {TD}
        <p>**Name**: Long An Ling Xin</p> <p>**Voice parameter**: longanlingxin</p>
        <p>**Characteristic**: Warm &amp; empathetic</p> <p>**Age**: 25</p> <p>**Gender**: Female</p>
        <p>**Language**: Chinese (Mandarin), English</p>
      </td>
      {TD}SSML: Supported</td>
    </tr>
    <tr>
      {TD}<p>**Name**: Long An Lu Feng</p> <p>**Voice parameter**: longanlufeng</p> <p>**Gender**: Male</p></td>
      {TD}SSML: Supported</td>
    </tr>
    <tr>
      {TD}<p>Audiobooks</p></td>
      {TD}<p>**Name**: Reader</p> <p>**Voice parameter**: longreader</p> <p>**Gender**: Male</p></td>
      {TD}SSML: Supported</td>
    </tr>
  </tbody>
</table>

### Not a model's section

## Base voices

- `{TTS}` base voice list (Excel): [{TTS} base voices.xlsx]({SHEET})
- Base voice preview audio package: [package.zip](https://files.example/package.zip)
"""


def xlsx(rows: list[list[str]], shared: bool = False) -> bytes:
    """A spreadsheet as Excel writes it: cells with their text in them, or as numbers into a shared table."""
    strings: list[str] = []
    out = []
    for r, row in enumerate(rows, 1):
        cells = []
        for c, value in enumerate(row):
            ref = f"{chr(65 + c)}{r}"
            if value == "":
                cells.append(f'<c r="{ref}" s="2"/>')
            elif shared:
                strings.append(value)
                cells.append(f'<c r="{ref}" t="s"><v>{len(strings) - 1}</v></c>')
            else:
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{value}</t></is></c>')
        out.append(f'<row r="{r}">{"".join(cells)}</row>')
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("xl/worksheets/sheet1.xml", f"<worksheet><sheetData>{''.join(out)}</sheetData></worksheet>")
        if shared:
            table = "".join(f"<si><t>{s}</t></si>" for s in strings)
            archive.writestr("xl/sharedStrings.xml", f"<sst>{table}</sst>")
    return data.getvalue()


HEAD = ["No.", "Name", "Voice Parameter", "Gender", "Age", "Voice Quality", "Applicable Scenario", "Language", "File"]
BASE = [
    HEAD,
    ["1", "Dragon Olivia", f"{TTS}-loongolivia", "Female", "26", "Plain &amp; Sincere", "Chat", "English", "a.wav"],
    ["2", "Dragon Moon", f"{TTS}-longmoon", "Male", "", "Radio Texture", "News", "Chinese", "b.wav"],
    ["3", "Listed above too", "longanlingxin", "Female", "25", "", "", "Chinese", "c.wav"],
    ["4", "No parameter", "", "Male", "30", "", "", "Chinese", "d.wav"],
]


def test_voices_from_qwens_page():
    models, sheets = voices.parse_page(PAGE)
    assert list(models) == ["qwen-audio-3.1-tts-flash", TTS] and sheets == {TTS: SHEET}
    emily, zora = models["qwen-audio-3.1-tts-flash"]
    assert emily == {
        "id": "Emily_v3.1",
        "name": "Emily",
        "gender": "Female",
        "accent": "British female",
        "language": "English",  # its tab says so for all of its rows
        "group": "Premium English voices",  # not "Korean": that tab holds a sample
        "preview": "https://files.example/emily-ko.wav",
    }
    assert zora == {
        "id": "qwen-audio-3.1-tts-flash-zora_bg",
        "name": "Zora (Зора)",
        "language": "Bulgarian",
        "gender": "Male",
        "group": "Additional language voices",
    }
    first, second, reader = models[TTS]
    assert first == {
        "id": "longanlingxin",
        "name": "Long An Ling Xin",
        "gender": "Female",
        "age": "25",
        "language": "Chinese (Mandarin), English",
        "style": "Warm & empathetic",
        "uses": "Social companionship (flagship voice)",
        "group": voices.SYSTEM_GROUP,
    }
    # the cell that spans two rows counts for the second too, and no longer for the third
    assert second["id"] == "longanlufeng" and second["uses"] == "Social companionship (flagship voice)"
    assert reader["id"] == "longreader" and reader["uses"] == "Audiobooks"
    assert voices.parse_page("# nothing here") == ({}, {})


def test_base_voices_from_a_spreadsheet():
    for shared in (False, True):
        found = voices.parse_sheet(xlsx(BASE, shared))
        assert [v["id"] for v in found] == [f"{TTS}-loongolivia", f"{TTS}-longmoon", "longanlingxin"]
        assert found[0] == {
            "name": "Dragon Olivia",
            "id": f"{TTS}-loongolivia",
            "gender": "Female",
            "age": "26",
            "style": "Plain & Sincere",
            "uses": "Chat",
            "language": "English",
            "group": voices.BASE_GROUP,
        }
        assert "age" not in found[1]  # an empty cell says nothing
    assert voices.parse_sheet(xlsx([])) == []


def test_finding_and_saying_a_voice():
    known = [*voices.parse_page(PAGE)[0][TTS], *voices.parse_sheet(xlsx(BASE))[:2]]
    ids = lambda found: [v["id"].removeprefix(f"{TTS}-") for v in found]  # noqa: E731
    assert ids(voices.matching(known, language="english")) == ["longanlingxin", "loongolivia"]
    assert ids(voices.matching(known, gender="Male")) == ["longanlufeng", "longreader", "longmoon"]
    assert ids(voices.matching(known, gender="male", language="chinese")) == ["longmoon"]
    assert ids(voices.matching(known, search="radio news")) == ["longmoon"]
    assert ids(voices.matching(known, search="olivia")) == ["loongolivia"]
    assert ids(voices.matching(known, group="base")) == ["loongolivia", "longmoon"]
    assert voices.matching(known, search="no such voice") == [] and len(voices.matching(known)) == 5
    said = voices.line(known[0])
    assert said == (
        "longanlingxin: Long An Ling Xin (Female, 25, Chinese (Mandarin), English). "
        "Warm & empathetic; Social companionship (flagship voice)"
    )
    assert voices.line({"id": "x"}) == "x: x"
    assert voices.line({"id": "x", "preview": "https://p/x.wav"}).endswith(". Sample: https://p/x.wav")


def test_the_list_that_ships():
    kept = voices.Voices()
    kept.load()
    assert kept.count > 1000 and kept.fetched_at > 1_780_000_000
    assert len(kept.of(TTS)) > 500 and kept.of("QWEN-AUDIO-3.0-TTS-PLUS") is kept.of(TTS)
    assert kept.default(TTS) == kept.of(TTS)[0]["id"] and kept.of("another-model") is None
    assert kept.default("another-model") is None
    for model, listed in kept.models.items():
        ids = [voice["id"] for voice in listed]
        assert len(set(ids)) == len(ids) and all(i and " " not in i for i in ids), model
        assert all(set(voice) <= {"id", *voices.FIELDS} for voice in listed), model
    assert len(voices.matching(kept.of(TTS), language="english")) >= 2
    again = json.loads(voices.dumped(kept.models, kept.fetched_at))  # the file's own form reads back the same
    assert again["models"] == kept.models and again["source"] == voices.SOURCE
    assert not kept.stale(0) and kept.stale(1) == (time.time() - kept.fetched_at > 86_400)


async def test_reading_the_list_again(tmp_path):
    served = {"page": PAGE, "sheet": xlsx(BASE), "asked": []}

    def answer(request: httpx.Request) -> httpx.Response:
        served["asked"].append(str(request.url))
        if str(request.url) == voices.PAGE_URL:
            return httpx.Response(200, text=served["page"]) if served["page"] else httpx.Response(503)
        if str(request.url) == SHEET and served["sheet"]:
            return httpx.Response(200, content=served["sheet"])
        return httpx.Response(404)

    path = str(tmp_path / "qwen-voices.json")
    kept = voices.Voices(path)
    async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
        assert await kept.refresh(client) and not kept.error
        assert served["asked"] == [voices.PAGE_URL, SHEET]
        # the page's own voices first, then the spreadsheet's that the page doesn't list already
        ids = [voice["id"] for voice in kept.of(TTS)]
        assert ids == ["longanlingxin", "longanlufeng", "longreader", f"{TTS}-loongolivia", f"{TTS}-longmoon"]
        assert kept.count == 7 and time.time() - kept.fetched_at < 60 and kept.default(TTS) == "longanlingxin"

        # kept in the data directory: the next start has it, being newer than the list that shipped
        later = voices.Voices(path)
        later.load()
        assert later.models == kept.models and later.count == 7

        # a spreadsheet that can't be had: the base voices known stay
        served["sheet"] = b""
        assert await kept.refresh(client) and len(kept.of(TTS)) == 5
        served["sheet"] = b"not a spreadsheet"
        assert await kept.refresh(client) and len(kept.of(TTS)) == 5

        # a page that fails, or gives far fewer voices than are known (its layout changed): the list stays
        read_at = kept.fetched_at
        served["page"] = ""
        assert not await kept.refresh(client) and "HTTPStatusError" in kept.error
        served["page"] = PAGE.split(f"### {TTS}")[0]  # two voices where seven are known
        served["sheet"] = xlsx([HEAD])
        assert not await kept.refresh(client) and "2 voices where 7 are known" in kept.error
        assert kept.count == 7 and kept.fetched_at == read_at


async def test_voices_through_queuerouter(make_stack):
    stack = make_stack(models_cache_s=0)
    qwen(stack, TTS, "qwen-audio-3.0-asr-flash", "another-tts-model")
    known = stack.app.state.voices
    known.models = {TTS: [*voices.parse_page(PAGE)[0][TTS], *voices.parse_sheet(xlsx(BASE))[:2]]}
    known.fetched_at = 1_800_000_000  # 2027-01-15
    async with httpx.AsyncClient(base_url=stack.url, timeout=30) as c:

        async def tool(name: str, **args) -> dict:
            r = await c.post(f"/mcp/media/{ACCESS_KEY}", json=call("tools/call", {"name": name, "arguments": args}))
            assert r.status_code == 200, r.text
            return r.json()["result"]

        said = (await tool("list_voices", model=TTS))["content"][0]["text"].splitlines()
        assert said[0] == f"5 of {TTS}'s 5 voices fit; 5 shown. Set voice to the id before the colon."
        assert said[1] == "Groups: System voices (3), Base voices (2)."
        assert said[2].startswith("- longanlingxin: Long An Ling Xin (Female, 25, Chinese (Mandarin), English).")
        assert said[-1] == f"From Qwen's voice page ({voices.SOURCE}), read 2027-01-15."
        narrowed = await tool("list_voices", model=TTS, language="English", gender="female", limit=1)
        said = narrowed["content"][0]["text"]
        assert said.startswith("2 of") and "1 shown" in said and "Narrow the list" in said and "loongolivia" not in said
        said = (await tool("list_voices", model=TTS, search="radio"))["content"][0]["text"]
        assert f"- {TTS}-longmoon: Dragon Moon (Male, Chinese). Radio Texture; News" in said
        unknown = await tool("list_voices", model="another-tts-model")
        assert unknown["content"][0]["text"].startswith("No list of voices is known for another-tts-model (lists")
        assert not unknown["isError"]

        # the same list over HTTP, for scripts
        asked = {"model": TTS, "gender": "male", "limit": "2"}
        r = await c.get("/v1/audio/voices", headers=stack.headers, params=asked)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["model"] == TTS and body["matched"] == 3 and body["total"] == 5 and body["read_at"] == 1_800_000_000
        assert [v["id"] for v in body["data"]] == ["longanlufeng", "longreader"]
        r = await c.get("/v1/audio/voices", headers=stack.headers)  # no model named: this key's first speech model
        assert r.status_code in (200, 404) and (r.status_code == 200) == (r.json().get("model") == TTS)
        r = await c.get("/v1/audio/voices", headers=stack.headers, params={"model": "another-tts-model"})
        assert r.status_code == 404 and r.json()["error"]["type"] == "voices_unknown"
        r = await c.get("/v1/audio/voices", headers=stack.headers, params={"model": "qwen-audio-3.0-asr-flash"})
        assert r.status_code == 404 and r.json()["error"]["type"] == "model_not_found"
        assert (await c.get("/v1/audio/voices")).status_code == 401

        # without a voice of the model's own (none, or one of OpenAI's), a model speaks with its first
        async def spoken_with(model: str, **said) -> str:
            r = await c.post("/v1/audio/speech", headers=stack.headers, json={"model": model, "input": "Hi", **said})
            assert r.status_code == 200, r.text
            return stack.mock["qwen_speech_requests"][-1]["input"]["voice"]

        assert await spoken_with(TTS) == "longanlingxin" and await spoken_with(TTS, voice="nova") == "longanlingxin"
        assert await spoken_with(TTS, voice="longreader") == "longreader"
        assert await spoken_with(TTS, voice="one-not-listed") == "one-not-listed"  # the provider decides
        assert await spoken_with("another-tts-model", voice="alloy") == media.DEFAULT_VOICE  # no voices known
