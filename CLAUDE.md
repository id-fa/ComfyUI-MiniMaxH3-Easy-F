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

- Python: a new module per area (`optimizer_guard.py`, `optimizer_backends.py`), imported by
  `nodes.py`. A fork module must not import `nodes.py`; what it needs from the settings it reads from
  the file itself (`stored_owner_settings`, `stored_settings`).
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

## Optimizer backends (`optimizer_backends.py`)

Upstream sends **every** optimization through `nodes._optimizer_http_json(api_url, api_key, model,
api_format, system_prompt, user_prompt, media_parts, ...)`: the editor route, `_optimize_prompt_on_run`,
Context Segments (whole and per segment) and `image_nodes.optimize_image_prompt`. The fork hangs off
that one function instead of adding branches to each caller:

- top of the function: a local format returns `optimizer_backends.generate_local(...)`;
- the request: `optimizer_backends.http_call(...)` replaces upstream's `requests.post` block;
- the result: `optimizer_backends.strip_output(_strip_optimizer_thoughts(text))`.

So a new backend is a new branch in `generate_local`, and it works in all of upstream's features at
once. `timeout_seconds` and `unload_ollama_after_optimize` are still in upstream's signature and still
passed by its callers, but nothing reads them: the `http_timeout` and `remote_unload_after` settings
replaced them. Other hooks: `canonical_format` / `fork_settings` in
`_normalize_prompt_optimizer_config`, `uses_api_endpoint` / `local_settings_complete` in
`_prompt_optimizer_settings_complete`, and `register_routes` plus the `@cancellable` decorator in
`_register_prompt_optimizer_route`.

The body of the module (everything above the "What nodes.py calls" banner) is the code from `feature`
moved as it was, names included, so `git show feature:CLAUDE.md` still describes it line for line:
the GGUF handler probing, `Qwen35ChatHandler` for `qwen3.5`+ and `bonsai`, the template prefix that
switches thinking off on llama-cpp 0.4.x, `_OptimizerThinkingOverflow` and the describe headroom, the
three ways `_strip_optimizer_output` used to leak, `_OPTIMIZER_GGUF_BUSY` and why unload is refused
mid-run. Read that before changing any of it. What is specific to this branch:

- **`media_parts` is upstream's flat list**, already shaped per format by `_optimizer_media_parts`
  (which gives `gguf` / `clip` the OpenAI `image_url` shape through its `else`). There are no
  per-asset items, so the describe pass labels images "Attached image N" in attachment order
  (`_attached_media_items`). Audio goes to Gemini only.
- **A video is stills behind an in-band note.** The one hook in `_optimizer_media_parts` sends a
  non-Gemini video to `video_still_parts`, which returns a text part (`OPTIMIZER_VIDEO_NOTE`: tag,
  frame count, timestamps) followed by the stills. The note is the only thing that says the frames
  are one clip, and the flat list has nowhere else to put it. `_attached_media_items` finds the group
  again through `_OPTIMIZER_VIDEO_NOTE_RE`, so **the note's opening and "The next N images" are parsed:
  change the wording in both places or the local backends fall back to treating the stills as
  separate images.** `_optimizer_gguf_json` therefore passes text parts through with the images.
  Frame selection is unchanged from `feature` (first, last, biggest changes; timestamps always
  stated) - its reasons are in the old notes.
- **Cancellation is by request id in a `ContextVar`** (`_REQUEST_ID`), set by `cancellable` from the
  body's `request_id` and carried into the worker by `asyncio.to_thread`. `_should_stop` uses it when
  set and `comfy.model_management.processing_interrupted` otherwise - never both, because that flag
  can be left raised by a Cancel pressed with nothing running. The id is deliberately not forgotten
  when a request ends: per-segment requests share one id and the ones still queued must see it.
  Upstream's handler turns the resulting exception into a 500, so `cancellable` rewrites the answer to
  a 409 `cancelled` when the id is in the registry.
- **`_OPTIMIZER_GGUF_RUN_LOCK` serializes local generations.** llama-cpp is not re-entrant and
  upstream runs segments in a thread pool (execution) or as parallel requests (editor).
- The local answer length is the `local_max_length` setting; upstream's `max_output_tokens` is only
  for the API formats.
- **`clip` is the `clip_model` file only**, and always two-stage: `_optimizer_clip_part_descriptions`
  describes each attached image, then `_optimizer_clip_generate` writes the prompt from text.
  `_optimizer_clip_json` behaves differently by caller, told apart by the request id: an editor
  request refuses to start next to a running workflow, clears a stale interrupt flag, installs the
  progress-bar cancel hook and turns `InterruptProcessingException` (a `BaseException`) into a
  cancel or an error; during execution none of that applies and the interrupt is re-raised for
  ComfyUI. `_optimizer_clip_after_generate` after every `generate` is not optional (decode graphs
  replayed into a freed KV cache; see the old notes).
- **The `clip_model` list is two categories**, `OPTIMIZER_CLIP_CATEGORIES = ("text_encoders",
  "prompt_expansion")` (user's request; a yaml key of `clip` is ComfyUI's alias for the first).
  `_optimizer_clip_files` lists and `_optimizer_clip_path` resolves in that order, and a category
  that is not registered is skipped rather than assumed.
- `ollama` is not a format here. `canonical_format` reads it as `openai` and `fork_settings` turns a
  stored `ollama` into `remote_unload_after` on. Upstream's `_unload_ollama_model` is dead code left
  in place to keep the diff small; do not call it, and when merging upstream do not let an
  `api_format == "ollama"` branch come back to life.
- JS: `web/minimax_h3_easy_f_optimizer.js` owns the format list, the fork's settings keys, the dialog
  rows (`buildForkOptimizerSettings`, which receives upstream's own row/select/switch factories), the
  cancel call and the `⏏` button. Its constants are duplicated from `optimizer_backends.py`; the
  server's normalization is authoritative.

## Media behind a bundle (`nodes_fork.py`, `web/minimax_h3_easy_f_media.js`)

Upstream has three transports into the `media` input: virtual links (`normalizeLinks`), a Media
Loader, and a Media Bridge. Its JS resolves mentions and optimizer resources for the first two only -
a bridged node has no virtual links, so upstream sees no media there. The fork adds the third, and
the `MiniMaxH3EasyMediaSwitch` node in front of either bundle source.

- **Anything that asks "what media does this node have" goes through `effectiveMediaLinks(node)`**
  (links or a bridge's media) after checking `mediaBundleSourceOf(node)` for a Media Loader, which
  keeps upstream's own path. `mentionOptions`, `promptOptimizerResources` and the mention half of the
  `graphToPrompt` patch do. Using `normalizeLinks` or the raw `getNativeMediaBridgeLink(...).source_id`
  for that question is the bug this replaces - the latter is the *switch*, not what it picked.
- The order `mediaBridgeSourceLinks` returns is the one `MiniMaxH3EasyMediaBridge.pack` walks (image
  -> video -> audio, bounded by the count widgets, unconnected slots skipped), because `pack` numbers
  items `1..n` in that order and `_resolve_reference_prompt` looks a `__MINIMAX_H3_REF_n__` up by
  `_MediaInput.input_index`. Change one side and every mention in a bridged workflow silently points
  at the wrong asset.
- `resolveMediaBundleSource` mirrors `MiniMaxH3EasyMediaSwitch.pick`: first input whose bundle **has
  items**. They must agree. The switch's inputs are `"*"`, not the bundle type, because the frontend
  resolves a bypassed bridge by passing one of its `"*"` inputs through.
- Bypassing a group only sets `node.mode` and fires no event, so `watchMediaBundle` polls the resolved
  source from `drawLinks`.
- The fork JS cannot import from upstream's script (it exports nothing), so `configureForkMedia`
  receives the helpers it needs. The resolution logic has no DOM in it and can be tested in node by
  swapping the `app` import for a stub.
- `nodes_fork.py` imports `nodes.py` (as upstream's `image_nodes.py` does) and is registered from
  `__init__.py`; `nodes.py` never imports it.

## Trigger words and per-image padding (`conditioning_extras.py`, `web/minimax_h3_easy_f_fit.js`)

Both hook into `MiniMaxH3Easy.generate` only - not the Selected Video Context subclass's own
`generate`, not Context Segments, not H3 Image.

- **Trigger words** are inserted right after `prompt = optimization.prompt` and the untouched prompt is
  kept as `reported_prompt` for the `auto_optimized_prompt` ui payload. Keep it that way: an
  optimizer that saw the words could reword or drop them, and a trigger reported back to the editor
  outlives the LoRA it belonged to. They go in before `_resolve_reference_prompt`, which is harmless
  because they are only prepended.
- **Padding has no node widgets on purpose.** `feature` had three combo widgets; upstream now restores
  widget values by position for three node variants (`repairConfiguredWidgetValues`), and the node's
  height is managed around a flexible DOM editor. The control is a toolbar button with a popover
  appended to `document.body`, which touches neither. Do not turn it back into widgets.
- Settings live in `node.properties["minimax_h3_media_fit"]`, keyed by the image's source
  (`source_id:source_slot`, or `file:<name>` for a Media Loader) so they follow the image through
  reordering and the keyframe-role swap.
- Transport is the hidden `media_fit_N` / `media_align_N` inputs, where N is `_MediaInput.input_index`
  - the same number `media_N`, a bridge's `pack` and a loader's `mediaIndex` use. `applyMediaFitToPrompt`
  is called in the `graphToPrompt` patch with `promptLinks`, the list this prompt's media was really
  numbered from (muted sources already dropped). `isTransportInputName` includes them through
  `isMediaFitTransportInputName`, or their sockets would show.
- There is no transparent fill and there cannot be one: keyframes and references both go through a
  3-channel VAE with no mask. In reference mode nothing is ever cropped - the image is grown to the
  canvas ratio (`padded_reference_size`), sized by the usual `_reference_aligned_size` /
  `_original_reference_size`, and `fit_image` does the contain + fill into that target.
- `_MiniMaxH3KeyframeSource` carries `fit` / `align` because the second-pass node re-frames the source
  at another resolution. Upstream's segment code reads `.image` from those sources with its own centre
  crop and ignores them.

## Testing the frontend

`web/*.js` can be exercised in a real browser without touching the user's install: start a second
ComfyUI from the same venv with `--base-directory <scratch>` (containing a `custom_nodes/<name>`
junction to this working tree), `--port 8199 --cpu --database-url sqlite:///:memory:`, and drive it
with the browser tools: build a graph with `LiteGraph.createNode`, read `app.graphToPrompt()`, click
the fork's buttons. Wait a few seconds after load before building the graph - the default workflow
loads late and replaces it. That instance writes its own `prompt_optimizer.json` into the working tree
(gitignored); delete it afterwards.

## Porting status

Done: route access, destination allowlist, API key handling; the `gguf` and `clip` backends, thinking
suppression and output cleanup, the two HTTP retries, `http_timeout`, cancel, `⏏`,
`remote_unload_after`, reference videos as sampled stills (`video_sample`), `@` mentions through a
Media Bridge, the Media Switch node, LoRA trigger words, and per-image padding. The 1 MP image cap is
applied for the text encoder only; upstream's own downscale (`_optimizer_image_upload_bytes`) covers
the rest.

**Dropped on purpose (user's decision, 2026-12-05):** the `optimizer_clip` node input. Only the
`clip_model` file variant of the `clip` format was ported. Do not bring the wired input back.

Still on `feature` only, in the order planned:
1. Prompt tabs (Source / Optimized fields), and with them **Force optimize on run**: it sends the
   *Source* field so a run never optimizes its own previous output, and without the Source / Optimized
   pair there is nothing to send. (`_has_role` needed nothing: upstream already has it.)
   Prompt tabs: Upstream rewrote the editor and added language modes, so
   this is a redesign against the new editor rather than a transplant. Port the tab strip CSS from the
   tip of `feature`, where the tab labels were enlarged at the user's request (9px was too small).

## Conventions

- All user-visible node/UI text is bilingual EN/ZH via the JS tables; Python error messages are English.
- Commit messages are short imperative one-liners.
