# hn-digest

A Mistral Workflows app that emails you a Hungarian tech-news digest from the Hacker News
front page, with a 1–2 minute podcast-style MP3 of the headlines.

## The `hn-tech-digest` workflow

One manual run (no schedule, no trigger):

1. Fetches the current HN front page (top 40 stories) from the public Hacker News API.
2. A Mistral LLM keeps only tech-industry news — personal blogs, Show HN, Ask HN, jobs and
   off-topic posts are dropped — and picks the top stories.
3. A second LLM call writes the Hungarian email digest (plain text + HTML) and a short
   Hungarian spoken script.
4. Mistral TTS (`voxtral-mini-tts-3-0`, the preset Hungarian voice Olivia) turns the script
   into an MP3.
5. The Gmail connector sends the email to your own address with the MP3 attached. If the
   audio is too large for an email attachment, it is uploaded to your Google Drive instead
   and the email links to it.

The workflow runs **on behalf of the user who starts it** (`on_behalf_of=True`), so the
Gmail and Drive connectors use that user's own credentials. It needs a hardened deployment.

## Running it

Start it from Mistral Studio (Workflows → `hn-tech-digest` → Start workflow), or with the
API as the signed-in user. Input:

| Field | Default | Meaning |
| --- | --- | --- |
| `recipient_email` | *(discovered)* | Destination address; when omitted, your own address is read from your Gmail (`from:me`) |
| `max_stories` | `10` | Number of tech stories in the digest (1–15) |
| `dry_run` | `false` | When `true`, the whole pipeline runs but no email is sent |

## Development

- `bun run install-all` — install both workspaces after cloning.
- `bunx nx run worker:test` — offline unit tests.
- `bunx nx run worker:typecheck`, `bunx nx run worker:semgrep` — static checks.
- `mistral apps dev` — local worker (needs `MISTRAL_API_KEY` in `.env`).
- `mistral apps deploy` — deploy the pushed commit as a managed deployment on Mistral Cloud.

The workflow code lives in `apps/worker/src/worker/workflows/hn_tech_digest.py`.
