"""Hacker News tech-industry digest, in Hungarian, with a podcast-style MP3 by email.

One manual run: fetch the HN front page, keep only tech-industry news, write a Hungarian
digest and a short spoken script, turn the script into speech with Mistral TTS, and send
everything to the triggering user's own Gmail address. Runs on behalf of the user (OBO) so
the Gmail and Drive connectors resolve that user's credentials.
"""

from datetime import timedelta
from typing import Optional

import mistralai.workflows as workflows
from mistralai.workflows import Depends
from mistralai.workflows.plugins.mistralai import (
    ChatCompletionRequest,
    UserMessage,
    chat_parse_to_model,
    get_mistral_client,
)
from mistralai.workflows.plugins.mistralai.connectors import (
    ConnectorClient,
    connector,
    uses_connectors,
)
from pydantic import BaseModel, Field

gmail = connector("gmail")
gdrive = connector("google_drive_mcp")

HN_API_BASE = "https://hacker-news.firebaseio.com/v0"
HN_ITEM_URL = "https://news.ycombinator.com/item?id={id}"
CHAT_MODEL = "mistral-medium-latest"
# mistral-large-latest returns thinking chunks that break structured-output parsing, so
# selection stays on the medium model; the deterministic pre-filter does the heavy lifting.
SELECT_MODEL = "mistral-medium-latest"
TTS_MODEL = "voxtral-mini-tts-3-0"
TTS_VOICE_ID = "voice_3146"  # Olivia, the preset Hungarian voice
FRONT_PAGE_SIZE = 40
# Activity payloads cap at 2 MB and Gmail attachments at ~4.1M base64 chars; stay well under both.
MAX_AUDIO_B64_CHARS = 1_800_000
MAX_DRIVE_B64_CHARS = 4_000_000


class Story(BaseModel):
    id: int
    title: str
    url: Optional[str] = None
    domain: Optional[str] = None
    score: int = 0
    by: str = ""
    comments: int = 0
    kind: str = "story"


class DigestInput(BaseModel):
    recipient_email: Optional[str] = None
    max_stories: int = Field(default=10, ge=1, le=15)
    dry_run: bool = False


class Verdict(BaseModel):
    id: int
    keep: bool
    reason: str


class Selection(BaseModel):
    verdicts: list[Verdict]


class Digest(BaseModel):
    subject: str
    text_body: str
    html_body: str
    script: str


class Audio(BaseModel):
    base64_mp3: Optional[str] = None
    drive_url: Optional[str] = None
    size_bytes: int = 0


class DigestResult(BaseModel):
    subject: str
    stories: list[str]
    script_words: int
    audio_size_bytes: int
    audio_location: str
    email_sent: bool
    recipient: Optional[str] = None


def _tool_json(result: object) -> object:
    """Unwrap the MCP envelope (`content[0].text` holds a JSON string) defensively."""
    import json

    node = result
    for _ in range(4):
        if isinstance(node, dict) and "content" in node:
            content = node["content"]
            if isinstance(content, list) and content and isinstance(content[0], dict):
                node = content[0].get("text", node)
                continue
        if isinstance(node, str):
            try:
                node = json.loads(node)
                continue
            except ValueError:
                return node
        return node
    return node


def _pick_from_address(node: object) -> Optional[str]:
    """Find the sender's address in a Gmail thread: 'From' headers and 'from'-like keys."""
    import re

    pattern = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
    candidates: list[str] = []

    def walk(value: object) -> None:
        if isinstance(value, dict):
            lowered = {str(k).lower(): v for k, v in value.items()}
            name = lowered.get("name")
            if isinstance(name, str) and name.lower() == "from":
                header_value = lowered.get("value")
                if isinstance(header_value, str):
                    candidates.extend(pattern.findall(header_value))
            for key, v in value.items():
                if "from" in str(key).lower() and isinstance(v, str):
                    candidates.extend(pattern.findall(v))
                walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)

    walk(node)
    if not candidates:
        return None
    return max(set(candidates), key=candidates.count)


def _pick_sender_address(node: object) -> Optional[str]:
    """Read the user's own address from a search_threads result (messages[].sender).

    Falls back to From-style headers and from-like keys for other response shapes.
    """
    import re

    pattern = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
    candidates: list[str] = []

    def walk(value: object, in_sender: bool = False) -> None:
        if isinstance(value, dict):
            for key, v in value.items():
                walk(v, in_sender or str(key).lower() in ("sender", "from"))
        elif isinstance(value, list):
            for v in value:
                walk(v, in_sender)
        elif isinstance(value, str) and in_sender:
            candidates.extend(pattern.findall(value))

    walk(node)
    if not candidates:
        return _pick_from_address(node)
    return max(set(candidates), key=candidates.count)


def build_send_email_arguments(
    recipient: str,
    subject: str,
    text_body: str,
    html_body: str,
    audio: Audio,
    date_label: str,
) -> dict:
    """Build the send_email tool arguments: MP3 attached, or a Drive link when it is too large."""
    body = text_body
    html = html_body
    attachments = None
    if audio.base64_mp3:
        attachments = [
            {
                "content": audio.base64_mp3,
                "filename": f"hn-tech-digest-{date_label}.mp3",
                "mimeType": "audio/mpeg",
            }
        ]
    elif audio.drive_url:
        body = f"{text_body}\n\nA hangfájl (MP3) meghallgatása: {audio.drive_url}"
        html = f'{html_body}<p><a href="{audio.drive_url}">A hangfájl (MP3) meghallgatása</a></p>'
    return {
        "to": [recipient],
        "subject": subject,
        "body": body,
        "htmlBody": html,
        "attachments": attachments,
    }


def _find_drive_link(node: object) -> Optional[str]:
    """Find a web link (or build one from the file id) in a create_file result."""
    link_keys = ("webviewlink", "webcontentlink", "alternatelink", "url")
    file_id: Optional[str] = None

    def walk(value: object) -> Optional[str]:
        nonlocal file_id
        if isinstance(value, dict):
            for key, v in value.items():
                if str(key).lower() in link_keys and isinstance(v, str) and v.startswith("http"):
                    return v
                if str(key).lower() == "id" and isinstance(v, str) and file_id is None:
                    file_id = v
            for v in value.values():
                found = walk(v)
                if found:
                    return found
        elif isinstance(value, list):
            for v in value:
                found = walk(v)
                if found:
                    return found
        return None

    link = walk(node)
    if link is None and file_id is not None:
        link = f"https://drive.google.com/file/d/{file_id}/view"
    return link


@workflows.activity(
    name="hn-fetch-frontpage",
    start_to_close_timeout=timedelta(seconds=120),
    retry_policy_max_attempts=3,
)
async def fetch_hn_stories(limit: int = FRONT_PAGE_SIZE) -> list[Story]:
    import asyncio
    import re

    import httpx

    async with httpx.AsyncClient(base_url=HN_API_BASE, timeout=15.0) as client:
        response = await client.get("/topstories.json")
        response.raise_for_status()
        ids = response.json()[:limit]

        items: list[dict] = []
        for chunk_start in range(0, len(ids), 10):
            chunk = ids[chunk_start : chunk_start + 10]
            responses = await asyncio.gather(
                *[client.get(f"/item/{item_id}.json") for item_id in chunk]
            )
            for item_response in responses:
                item_response.raise_for_status()
                items.append(item_response.json())

    stories: list[Story] = []
    for item in items:
        if not item or item.get("type") not in {"story", "ask", "show", "job", "poll"}:
            continue
        url = item.get("url")
        domain = None
        if url:
            match = re.match(r"https?://([^/]+)", url)
            domain = match.group(1) if match else None
        stories.append(
            Story(
                id=item["id"],
                title=item.get("title", ""),
                url=url,
                domain=domain,
                score=item.get("score", 0) or 0,
                by=item.get("by", ""),
                comments=item.get("descendants", 0) or 0,
                kind=item.get("type", "story"),
            )
        )
    if not stories:
        raise workflows.WorkflowError("hn_frontpage_empty", non_retryable=True)
    return stories


@workflows.activity(
    name="hn-select-tech-stories",
    start_to_close_timeout=timedelta(seconds=180),
    retry_policy_max_attempts=3,
)
async def select_tech_stories(stories: list[Story], max_stories: int) -> list[Story]:
    import re

    # Deterministic exclusions the model cannot override: non-story item kinds and the
    # classic self-promotion / discussion title prefixes.
    prefix = re.compile(r"^\s*(show|ask|poll|job)\s+hn\s*:", re.IGNORECASE)
    candidates = [
        s
        for s in stories
        if s.kind == "story" and not prefix.match(s.title)
    ]
    if not candidates:
        raise workflows.WorkflowError("hn_no_tech_stories_selected", non_retryable=True)
    lines = "\n".join(
        f"id={s.id} | score={s.score} | comments={s.comments} | "
        f"domain={s.domain or 'none'} | {s.title}"
        for s in candidates
    )
    request = ChatCompletionRequest(
        model=SELECT_MODEL,
        messages=[
            UserMessage(
                content=(
                    "You filter a Hacker News front-page snapshot for a tech-industry news digest.\n\n"
                    "For EACH story below, decide keep=true or keep=false with a short reason "
                    "(3-6 words).\n\n"
                    "keep=true ONLY for clear tech-industry news: company news, product launches, "
                    "funding and acquisitions, engineering breakthroughs, software engineering "
                    "practice, tech policy and regulation, and science or research with clear "
                    "industry impact.\n\n"
                    "keep=false for everything else: personal blogs and personal essays, hobby "
                    "projects, any title starting with 'Show HN:' (always exclude), 'Ask HN' text "
                    "posts, job posts, polls, sports, entertainment, health or drug policy, retro "
                    "and opinion essays (even about tech), market reports signed by an individual "
                    "author, and politics unrelated to tech.\n\n"
                    "Be strict: when in doubt, keep=false. Do not keep a story just to fill a "
                    "quota.\n\n"
                    f"Stories:\n{lines}"
                )
            )
        ],
    )
    selection = await chat_parse_to_model(Selection, request)
    by_id = {s.id: s for s in candidates}
    kept_ids = {v.id for v in selection.verdicts if v.keep and v.id in by_id}
    chosen = sorted(
        (s for s in candidates if s.id in kept_ids),
        key=lambda s: s.score,
        reverse=True,
    )
    if not chosen:
        raise workflows.WorkflowError("hn_no_tech_stories_selected", non_retryable=True)
    return chosen[:max_stories]


@workflows.activity(
    name="hn-write-digest",
    start_to_close_timeout=timedelta(seconds=240),
    retry_policy_max_attempts=3,
)
async def write_digest(stories: list[Story], date_label: str) -> Digest:
    lines = "\n".join(
        f"- {s.title} | {s.url or HN_ITEM_URL.format(id=s.id)} | domain: {s.domain or 'news.ycombinator.com'} | "
        f"points: {s.score} | comments: {s.comments} | discussion: {HN_ITEM_URL.format(id=s.id)}"
        for s in stories
    )
    request = ChatCompletionRequest(
        model=CHAT_MODEL,
        messages=[
            UserMessage(
                content=(
                    "You write a Hungarian-language tech news digest from these Hacker News stories "
                    f"of {date_label}. Write ALL output fields in fluent, natural Hungarian.\n\n"
                    "Stories:\n" + lines + "\n\n"
                    "Produce four fields:\n"
                    "1. subject: a Hungarian email subject line, max 80 characters, e.g. "
                    f"'HN tech hírek – {date_label}: <a legfontosabb hír röviden>'.\n"
                    "2. text_body: a plain-text Hungarian digest. A one-sentence Hungarian intro, "
                    "then a numbered list: for each story a Hungarian headline (translate the "
                    "original title), a 1-2 sentence Hungarian summary of what happened and why it "
                    "matters, and the source domain in parentheses. End with one Hungarian sentence "
                    "pointing to the discussion links.\n"
                    "3. html_body: the same digest as simple HTML (h2, p, ol, li, a). Link each "
                    "headline to the story URL and add the HN discussion link per item. No "
                    "scripts, no external CSS.\n"
                    "4. script: a podcast-style Hungarian spoken script of 200-260 words (count the "
                    "words before finishing; if under 200, expand with one more spoken sentence per "
                    "story) that presents the top headlines. Friendly radio-host tone: a short "
                    "greeting, the headlines with one spoken sentence each, and a sign-off. Pure "
                    "speakable text: no URLs, no markdown, no bullet characters, no stage "
                    "directions. Do not invent facts that are not in the stories."
                )
            )
        ],
    )
    return await chat_parse_to_model(Digest, request)


@workflows.activity(
    name="hn-generate-audio",
    start_to_close_timeout=timedelta(seconds=600),
    retry_policy_max_attempts=3,
)
async def generate_audio(
    script: str,
    date_label: str,
    drive: ConnectorClient = Depends(gdrive),
) -> Audio:
    import base64

    client = get_mistral_client()
    # No `language` parameter: the API rejects it for this model, and the model speaks the
    # language of the input text, which is Hungarian.
    response = await client.audio.speech.complete_async(
        model=TTS_MODEL,
        input=script,
        voice_id=TTS_VOICE_ID,
        response_format="mp3",
    )
    audio_b64 = response.audio_data
    if not audio_b64:
        raise workflows.WorkflowError("tts_empty_audio", non_retryable=True)
    size_bytes = len(base64.b64decode(audio_b64))
    if len(audio_b64) <= MAX_AUDIO_B64_CHARS:
        return Audio(base64_mp3=audio_b64, size_bytes=size_bytes)

    # Too large to cross an activity boundary or attach to an email: put it on Drive instead.
    if len(audio_b64) > MAX_DRIVE_B64_CHARS:
        raise workflows.WorkflowError(
            "tts_audio_too_large", non_retryable=True
        )
    result = await drive.call_tool(
        tool_name="create_file",
        arguments={
            "title": f"hn-tech-digest-{date_label}.mp3",
            "base64_content": audio_b64,
            "content_mime_type": "audio/mpeg",
        },
    )
    link = _find_drive_link(_tool_json(result))
    if link is None:
        raise workflows.WorkflowError("drive_upload_no_link", non_retryable=True)
    return Audio(drive_url=link, size_bytes=size_bytes)


@workflows.activity(
    name="gmail-find-own-address",
    start_to_close_timeout=timedelta(seconds=90),
    retry_policy_max_attempts=3,
)
async def find_own_email_address(gmail_client: ConnectorClient = Depends(gmail)) -> str:
    result = await gmail_client.call_tool(
        tool_name="search_threads",
        arguments={"query": "in:sent", "pageSize": 5},
    )
    address = _pick_sender_address(_tool_json(result))
    if address:
        return address
    raise workflows.WorkflowError(
        "gmail_own_address_not_found",
        non_retryable=True,
    )


@workflows.activity(
    name="gmail-send-digest",
    start_to_close_timeout=timedelta(seconds=90),
    retry_policy_max_attempts=1,
)
async def send_digest_email(
    recipient: str,
    subject: str,
    text_body: str,
    html_body: str,
    audio: Audio,
    date_label: str,
    gmail_client: ConnectorClient = Depends(gmail),
) -> None:
    await gmail_client.call_tool(
        tool_name="send_email",
        arguments=build_send_email_arguments(
            recipient, subject, text_body, html_body, audio, date_label
        ),
    )


@workflows.workflow.define(name="hn-tech-digest", on_behalf_of=True)
@uses_connectors(gmail, gdrive)
class HnTechDigestWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, input: DigestInput) -> DigestResult:
        date_label = workflows.workflow.now().strftime("%Y-%m-%d")
        stories = await fetch_hn_stories(FRONT_PAGE_SIZE)
        selected = await select_tech_stories(stories, input.max_stories)
        digest = await write_digest(selected, date_label)
        audio = await generate_audio(digest.script, date_label)

        recipient = input.recipient_email
        email_sent = False
        if not input.dry_run:
            if recipient is None:
                recipient = await find_own_email_address()
            await send_digest_email(
                recipient,
                digest.subject,
                digest.text_body,
                digest.html_body,
                audio,
                date_label,
            )
            email_sent = True

        return DigestResult(
            subject=digest.subject,
            stories=[s.title for s in selected],
            script_words=len(digest.script.split()),
            audio_size_bytes=audio.size_bytes,
            audio_location=(
                "attachment" if audio.base64_mp3 else ("drive" if audio.drive_url else "none")
            ),
            email_sent=email_sent,
            recipient=recipient,
        )
