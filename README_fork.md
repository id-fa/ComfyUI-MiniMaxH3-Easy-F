# Fork changes

This is a fork of [`ComfyUI-MiniMaxH3-Easy`](https://github.com/nkxx188/ComfyUI-MiniMaxH3-Easy).

[`README.md`](README.md) and [`README_CN.md`](README_CN.md) are kept identical to
upstream. Everything this fork adds or changes is documented here.

This branch is the fork rebuilt on **upstream 1.4.1**. The fork's features are
being ported onto it one at a time, and only what is listed below is present.
The earlier line of the fork (`1.0.13-modN`, branch `feature`) has more features
but none of upstream's since 1.0.13; workflows saved with it are **not**
compatible with this branch.

Fork code lives in its own files (`optimizer_guard.py`,
`web/minimax_h3_easy_f_guard.js`) and is hooked into upstream's files through
short calls marked `Fork:`, so that later upstream releases can be merged.

---

## Who may call the prompt optimizer routes

Upstream's `/minimax_h3_easy/*` routes answer anyone who can reach ComfyUI's
port. `POST prompt_optimizer_settings` reads its body with `request.json()`,
which ignores `Content-Type`, so a cross-origin `text/plain` "simple request"
reaches it with no preflight — any web page open in the same browser could
repoint `api_url`, and the next `✦` would send the API key, the prompt and the
reference images to that address. ComfyUI has no login, so "the editor page sent
this" is the only authority there is, and every route now establishes it:

- **Same origin.** `Sec-Fetch-Site: cross-site` is refused, and so is an `Origin`
  that does not name the `Host` the request was sent to. ComfyUI core has a
  middleware like this, but only for loopback and not at all under
  `--enable-cors-header`, so it is not relied on.
- **A per-process token.** Every route but `GET prompt_optimizer_settings` wants
  the `X-MiniMax-H3-Easy-Token` header. The value is minted when ComfyUI starts
  and handed out by that one GET, whose answer a cross-origin page can request
  but not read. A custom header also makes the request non-simple, so a browser
  preflights it. The token dies with the server: a page that outlived a restart
  gets one `403`, refetches the settings and repeats the call by itself.
- **No DNS name from this machine.** A connection from loopback must have an IP
  literal or `localhost` as its `Host`. A DNS name there is what a rebinding page
  looks like — it is same-origin with itself and can read the token, so neither
  other check stops it. If ComfyUI sits behind a reverse proxy on the same
  machine, list its name under `"allowed_hosts"` in `prompt_optimizer.json`. That
  key is hand-edited only: the settings route never writes it.

**The API key no longer travels back to the editor.** The settings GET blanks it
and reports `api_key_set` instead. The dialog's key field therefore opens empty
with a *stored* placeholder: leave it alone and the key is kept, type to replace
it, type and clear to remove it.

A refused request is logged (`MiniMax H3 Easy: refused POST …: <reason>`) and
answered with `403` and the same reason.

### Scope

`optimizer_guard.py` (`request_problem`, `refusal`, `public_settings`,
`merge_update`), `_update_prompt_optimizer_config` in `nodes.py`, and
`callPromptOptimizerRoute` in `web/minimax_h3_easy_f_guard.js`. **Restart ComfyUI and hard refresh** — an old
page against a new server has no token and every `✦` would be refused. Scripts
that called these routes directly must fetch the token first.

---

## Where the optimizer may send a request

The section above decides *who* may call the routes. This one decides *where*
the server may connect once called, which is not the request's choice either.
`POST prompt_optimizer_settings` sets `api_url`; `✦` and "Optimize when workflow
runs" then send the API key, the prompt and the references there and
hand the reply (or the first 1000 characters of the error) back. Whoever reaches
that route therefore picks where this ComfyUI process connects and reads the
answer — a server-side request forgery, the finding the Comfy Registry raised
against `ComfyUI-LLM-Widget` over the same shape of route. The fix is the same
one: an owner-held allowlist outside every route and workflow.

A request to an API backend (`openai`, `responses`, `gemini`, `ollama`) is only sent to a
destination listed under `allowed_api_urls` in `prompt_optimizer.json`. The
comparison is by **scheme, host and port** (the origin); the path does not
matter, and `127.0.0.1`, `::1` and `localhost` count as the same host. The
default:

```json
"allowed_api_urls": [
  "http://localhost:1234",
  "http://localhost:11434",
  "http://localhost:8080",
  "http://localhost:8000",
  "https://api.openai.com",
  "https://generativelanguage.googleapis.com"
]
```

That is LM Studio (1234), Ollama (11434), llama.cpp server (8080) and vLLM
(8000) on their default ports, plus the official OpenAI and Gemini endpoints. For
another port or another server — OpenRouter, a box on the LAN — open
`prompt_optimizer.json` next to `nodes.py` in a text editor and add it to the
array. No restart is needed; the next request reads the file. A file written
before this key existed gets the default list; an empty list means nothing is
allowed.

- The ⚙ dialog shows the current list under the API URL field but **cannot
  change it**: whatever the settings route sends for this key is ignored, and
  saving a URL that is not on the list is refused on the spot with a `400` that
  names the file.
- Every outbound request goes through one function that checks the destination
  again right before sending, so a check cannot be skipped by a new caller. That
  includes upstream's Ollama unload call (`keep_alive: 0`).
- HTTP redirects are not followed: a `3xx` is an error. The allowlist was
  checked against the URL asked for, not where the server points, and following
  it would send the same `Authorization` header there.
- Link-local (`169.254.*`, where cloud metadata services live), unspecified and
  multicast addresses are refused even when listed. Loopback, private and LAN
  addresses are fine when listed — the LLM server usually *is* on one.
- A bare `host:port` without a scheme is completed to `http://` for `localhost`,
  loopback and private addresses and to `https://` for anything else. Before
  this change every bare URL became `https://`, which is why `localhost:1234`
  had to be typed with its scheme.

### Scope

`optimizer_guard.py` (`DEFAULT_ALLOWED_API_URLS`, `url_origin`,
`allowed_origins`, `destination_problem`, `http_request`,
`normalize_base_url`), its call sites in `nodes.py` (`_optimizer_http_json`,
`_unload_ollama_model`, `_normalize_optimizer_base_url`,
`_update_prompt_optimizer_config`), and the API URL hint in the ⚙ dialog in
`web/minimax_h3_easy_ui.js`. **Restart ComfyUI and hard refresh.** If your API
URL is not one of the defaults above, the next save and the next `✦` will tell
you to add it to the file.
