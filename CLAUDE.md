# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A fork (`id-fa/ComfyUI-MiniMaxH3-Easy-F`) of the ComfyUI custom-node pack
`nkxx188/ComfyUI-MiniMaxH3-Easy`. Branch `feature-1.4` is the fork **rebuilt on upstream 1.4.1**; the
fork's features are being ported onto it one at a time. Remote `upstream` is the original repository.

The older line of the fork is branch `feature` (`1.0.13-modN`, upstream 1.0.13 plus ~5500 lines inside
upstream's two files). It could no longer be merged with upstream, which is why this branch exists. It
is the **source to port from**: `git show feature:nodes.py`, `git show feature:web/minimax_h3_easy_f_ui.js`,
and `git show feature:CLAUDE.md`, whose notes on the optimizer backends record failures that were
expensive to find. Workflow compatibility with that line is explicitly not a goal.

There is no build system, no test suite and no linter.

## The rule that keeps this mergeable

**Fork code goes in fork-owned files. Upstream's files get hooks, not features.**

- Python: a new module per area (`optimizer_guard.py`), imported by `nodes.py`. A fork module must not
  import `nodes.py`.
- JS: a new file under `web/` named `minimax_h3_easy_f_*.js`, imported by `web/minimax_h3_easy_ui.js`.
  Do not rename or split upstream's file.
- Every edit inside an upstream file is as small as it can be and carries a comment starting `Fork:`.
  `git diff upstream/main -- nodes.py web/minimax_h3_easy_ui.js` should stay readable in one sitting; if
  a port makes it grow by hundreds of lines, the code belongs in a fork file instead.
- `README.md` / `README_CN.md` stay byte-identical to upstream. Document every fork change in
  `README_fork.md`, and say there which upstream behaviour it supersedes.
- Files are LF. Writing them from Python needs `newline=""`, or the whole file shows up as changed.

## Development loop

- Python changes require a **full ComfyUI restart**; `web/*.js` changes a **browser hard refresh**.
- The installed copy ComfyUI runs is separate from this working tree; nothing here runs without it.
- `prompt_optimizer.json` (repo root, gitignored) holds a **plaintext API key**. Never read it into
  output, commit it, or include it in packaging.
- Routes can be exercised without a browser: stub `server.PromptServer.instance.routes` with an
  `aiohttp.web.RouteTableDef` before importing the package from a scratch copy, then drive the handlers
  with `aiohttp.test_utils.TestClient`. Use a scratch copy so the real settings file is never touched.

## Prompt optimizer access (`optimizer_guard.py`)

Upstream's `/minimax_h3_easy/*` routes answer anyone who can reach the port, and
`await request.json()` ignores `Content-Type`, so a cross-origin `text/plain` "simple request" can
repoint `api_url` and the next optimization sends the API key, the prompt and the references there.
`ComfyUI-LLM-Widget` was banned from the Comfy Registry for this shape of route
(`UNAUTHENTICATED_SIDE_EFFECT`, then `ssrf`). Two independent checks:

**Who may call a route** — `refusal(request)` first in every handler:
- same origin: `Sec-Fetch-Site: cross-site` and an `Origin` that does not match `Host` are refused.
  Core's own middleware only covers loopback and is off under `--enable-cors-header`;
- `TOKEN_HEADER` must carry `ROUTE_TOKEN`, minted per process and handed out only by
  `GET prompt_optimizer_settings` (the one route checked with `token=False`);
- a connection from loopback must have an IP literal or `localhost` as its `Host` (a DNS name there is
  a rebinding page). `allowed_hosts` in `prompt_optimizer.json` is the escape hatch for a local
  reverse proxy.

**A new route must call `optimizer_guard.refusal(request)` first, and a new JS call must use
`callPromptOptimizerRoute` (`web/minimax_h3_easy_f_guard.js`), not `api.fetchApi`.** That helper
refetches the token and retries once on a 403, because the token dies with the server while the page
lives on. A call that waits on a model passes `timeoutMs: null`: frontend 1.55+ aborts `fetchApi`
after 60 s.

**Where the server may connect** — `allowed_api_urls`, an owner-held list of origins:
- hand-edited in `prompt_optimizer.json` only. `merge_update` puts the stored `allowed_hosts` /
  `allowed_api_urls` back over whatever a request sent, and `_update_prompt_optimizer_config`
  (`nodes.py`) refuses a save whose URL is off the list with a `ValueError` the route turns into a 400.
  A missing key means `DEFAULT_ALLOWED_API_URLS`; an empty list means nothing is allowed;
- compared by origin (`url_origin`): scheme, host, port, loopback folded to `localhost`. Link-local,
  unspecified and multicast literals are refused even when listed;
- **every outbound request goes through `optimizer_guard.http_request`, never `requests.post`.** It
  reads the list from the file itself (`stored_owner_settings`), not from an argument, and sends with
  `allow_redirects=False`, turning a 3xx into an error;
- `_optimizer_http_json` also calls `check_destination` before its `try`, because its
  `except ValueError` would report a refusal as "invalid JSON".

Do not make the check "block private ranges": the LLM server *is* on loopback or the LAN, and the
owner's explicit entry is the authority. Do not add a route or a dialog control that edits the list.

**The API key never goes back to the editor**: `public_settings` blanks it and adds `api_key_set`; the
dialog sends `api_key_keep` when the field was not touched. JS code that asks "is a key configured"
reads `api_key_set`, never `api_key`.

Upstream's `_normalize_prompt_optimizer_config` writes only the keys it knows, so the two owner keys
are added there through `optimizer_guard.owner_settings(source)`. If a merge drops that line, the next
save silently resets the allowlist to the default.

## Porting status

Done: route access, destination allowlist, API key handling.

Still on `feature` only, in the order planned:
1. Optimizer backends — `gguf`, `clip` (`clip_model` file and wired encoder), cancel, `⏏` unload,
   `http_timeout`, video frame selection with timestamps, the 1 MP image cap, thinking suppression
   and `_strip_optimizer_output`, the JPEG retry for LM Studio.
2. Remote unload by probing (LM Studio `/api/v1/models`, Ollama `/api/ps`) with `remote_unload_after`.
   **Decided:** this replaces upstream's `ollama` api_format, which differs from `openai` only by the
   unload call. `ollama` stays accepted as an alias of `openai` (upstream settings and sample workflows
   carry it) and a stored `ollama` counts as `remote_unload_after` on. Until this is ported upstream's
   `_unload_ollama_model` is left in place, routed through `http_request`.
3. `MiniMaxH3EasyMediaSwitch`, per-image padding, LoRA `trigger_words`, force optimize on run,
   model-name matching additions in `_has_role`.
4. Prompt tabs (Source / Optimized fields) and the settings modal. Upstream rewrote the editor and
   added language modes, so this is a redesign against the new editor rather than a transplant.

## Conventions

- All user-visible node/UI text is bilingual EN/ZH via the JS tables; Python error messages are English.
- Commit messages are short imperative one-liners.
