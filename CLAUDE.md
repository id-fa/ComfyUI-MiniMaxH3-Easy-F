# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A fork (`id-fa/ComfyUI-MiniMaxH3-Easy-F`) of the ComfyUI custom-node pack
`nkxx188/ComfyUI-MiniMaxH3-Easy`. Branch `feature-1.4` is the fork **rebuilt on upstream 1.4.1**, with
the fork's features ported onto it. Remote `upstream` is the original repository.

The older line of the fork is branch `feature` (`1.0.13-modN`, upstream 1.0.13 plus ~5500 lines inside
upstream's two files). It could no longer be merged with upstream, which is why this branch exists. It
is the **source to port from**: `git show feature:nodes.py`, `git show feature:web/minimax_h3_easy_f_ui.js`,
and `git show feature:CLAUDE.md`, whose notes on the optimizer backends record failures that were
expensive to find. Workflow compatibility with that line is explicitly not a goal, with one exception the
user asked for (2026-12-05): the prompts in its tabs are converted on load (`migrateLegacyPromptTabs`).

There is no build system, no test suite and no linter.

## The rule that keeps this mergeable

**Fork code goes in fork-owned files. Upstream's files get hooks, not features.**

- Python: a new module per area (`optimizer_guard.py`, `optimizer_backends.py`, `media_trim.py`, `segment_encode.py`,
  `text_encoder_device.py`), imported by
  `nodes.py` (`audio_clean.py` is imported by `nodes_fork.py` only). A fork module must not import `nodes.py`; what it needs from the settings it reads from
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

- **Muse Glimmer 1.5 / Muse Spark Open (`_is_muse_gguf_name`, `OPTIMIZER_GGUF_FAMILY_MUSE`)**,
  ported from ComfyUI-LLM-Widget 0.2.15 and checked against a local `Muse-Glimmer-1.5-30B` GGUF
  with llama-cpp-python 0.4.11 (text and image). It has no off switch, only `reasoning_effort`
  (`low`…`xhigh`, default `xhigh`), which `OPTIMIZER_GGUF_TEMPLATE_PREFIX` already sets on the
  text route. The thought is addressed, not tagged — the raw reply is
  ` to=self<|message|>…<|start|>assistant to=user<|message|>prompt`, `<|eom|>` / `<|eot|>` being
  control tokens llama-cpp renders as nothing — so `_OPTIMIZER_FINAL_RECIPIENT_RE` cuts to the
  last `to=user<|message|>`, only in a reply that begins as a recipient block. **Do not add a
  stop string for it** (`<|start|>` and `<|eom|>` sit between thought and prompt) and do not
  prepend `/no_think`. Vision is `GenericMTMDChatHandler` with `chat_format=None` and
  `extra_template_arguments={"reasoning_effort": …}`, with no LLaVA fallback on purpose; a build
  before 0.4.11 fails on the first turn with `unknown projector type`, which
  `_optimizer_gguf_call` rewrites into an error the user can act on.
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
- **The `prompt_optimizer_settings` row is a button** (`installPromptOptimizerSettingsButton`, first
  line of upstream's `bindPromptOptimizerWidgetCallbacks`): a DOM widget spliced into the toggle's
  place with its name and a serialized `false`, so `widgets_values` stays positional for
  `repairConfiguredWidgetValues`. `computeLayoutSize` is shadowed on purpose (a DOM widget that has
  one shares a tall node's spare height in the Vue renderer). The dialog's width and the
  `minmax(0, 1fr)` form column are fork CSS in the same file (`ensureForkStyles`), overriding
  upstream's by specificity: upstream's implicit `auto` column let one long GGUF path in a select
  menu widen every row.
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
- **A Media Loader has hidden `image_N` / `audio_N` / `video_N` widgets**
  (`syncMediaLoaderFilenameWidgets`), one per enabled file, for name-based readers such as
  PromptPalette-F's Node Value Template. Their values are getters over `media_state`; only the set of
  widgets is synced, from `mediaLoaderWriteState` and `mediaLoaderRender`. `options.serialize = false`
  is what keeps them out of the prompt, and `MiniMaxH3EasyMediaLoader.load` takes no `**kwargs`, so
  losing it breaks every run.
- `nodes_fork.py` imports `nodes.py` (as upstream's `image_nodes.py` does) and is registered from
  `__init__.py`; `nodes.py` never imports it.

## Trimming and downscaling a Media Loader video (`media_trim.py`, `web/minimax_h3_easy_f_trim.js`)

Double-clicking a video card opens an editor that cuts a window of at most 15 seconds
(`MAX_TRIM_SECONDS`, duplicated in the JS; the server's is authoritative). Modelled on
`D:\_CODE\ComfyUI-LoadGifAsVideo`'s Load Video (Trim & Loop Assist) without the loop search - and,
so far, without its crop box, speed and waveform, which were not asked for. The same editor sets a
downscale.

- **The windows are not in the `media_state` widget.** Upstream's `mediaLoaderState` /
  `mediaLoaderWriteState` and `_media_loader_normalize_state` all rebuild entries from `filename` and
  `enabled` and would drop anything else. They live in `node.properties["minimax_h3_media_trim"]`
  (`{ filename: [start, end] }`, seconds), and `applyMediaTrimToPrompt` writes them into the
  **prompt's** `media_state` as `"trim": [start, end]` in the `graphToPrompt` patch. The server reads
  that key with `media_trim.edits_from_state` beside upstream's normalization, not through it.
  Because the input string changes, ComfyUI's cache re-runs the loader without `IS_CHANGED` knowing
  about trims.
- Keyed by filename, which the loader keeps unique. `pruneMediaTrims` (in `mediaLoaderWriteState`,
  not in the render path - that also runs while a workflow is still loading) drops the window of a
  removed file.
- `setMediaEdit` ends by writing the unchanged state back through `mediaLoaderWriteState`: that is
  upstream's own "the library changed", which marks the graph dirty and clears the optimizer markers
  of the nodes this loader feeds.
- Seconds, not frames, because the editor previews with a `<video>` on `/view` and has no route of
  its own (so nothing for `optimizer_guard`). Decoding is ComfyUI's `VideoFromFile(start_time=,
  duration=)`, which seeks and is exact by pts; `video_components` takes the class as an argument
  because fork modules do not import `nodes.py`.
- The optimizer sees the window too: `mediaTrimAssetFields` adds `trim` to the asset descriptor in
  `promptOptimizerResources`, and `video_still_parts(..., window)` samples inside it and reports
  times from its start. Gemini is sent the file whole (upstream's path) and is not trimmed.
- The editor captures `keydown` / `keyup` / `keypress` on the document and stops them, so ComfyUI's
  shortcuts cannot fire under it; a new key goes in `onKeyDown` there.
- **Downscale is a second property beside the trims**, `node.properties["minimax_h3_media_scale"]`
  (`{ filename: longest side in px }`), sent as `"scale"` on the same prompt entry and read by the same
  `edits_from_state` into a `VideoEdit(trim, scale)`. Everything above about the trims holds for it
  (not in the widget, pruned with the file, `setMediaEdit` writes both). It was asked for as a
  WebCodecs re-encode in the browser and the user chose this instead (2026-12-05): no re-encode, no
  muxer to ship, and WebCodecs needs a secure context, which a LAN `http://` address is not.
- **The frames are shrunk inside ComfyUI's decoder**, by subclassing whatever `VideoFromFile` is
  passed in and wrapping its private generator `_decode_frames` (`_shrinking`). That is the whole
  point - `get_components` otherwise stacks every full-size frame as float32 first - and it keeps
  ComfyUI's own rotation, HDR and alignment handling. `_shrink_frame` must return the dtype it was
  given: ComfyUI's frame store takes 8-bit or float arrays depending on the source. Because the hook
  is private, `_shrink_components` checks the finished tensor and resizes it there (with a warning)
  when the hook did not run; do not remove that as dead code. `scaled_size` is mirrored in the JS
  (`scaledSize`) only for the size the editor announces.

## Trigger words, aspect ratio override and per-image padding (`conditioning_extras.py`, `web/minimax_h3_easy_f_fit.js`)

Both hook into `MiniMaxH3Easy.generate` only - not the Selected Video Context subclass's own
`generate`, not Context Segments, not H3 Image.

- **Trigger words** are inserted right after `prompt = optimization.prompt` and the untouched prompt is
  kept as `reported_prompt` for the `auto_optimized_prompt` ui payload. Keep it that way: an
  optimizer that saw the words could reword or drop them, and a trigger reported back to the editor
  outlives the LoRA it belonged to. They go in before `_resolve_reference_prompt`, which is harmless
  because they are only prepended.
- **`aspect_ratio_override` is a separate `"*"` socket, not a change to the `aspect_ratio` combo.**
  Upstream's `graphToPrompt` patch overwrites `aspect_ratio` with the widget value (a link there is
  dropped), a list-typed combo passes the server's link check only for `"*"` outputs, and changing its
  type would shift the positional widget values. `override_aspect_ratio` reads any value as a ratio
  and snaps it to a key of `ASPECT_RATIOS` (passed in): `MiniMaxH3Context.aspect_ratio` is looked up
  by name downstream, so an arbitrary ratio must not get through. Unreadable input raises.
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

## Prompt tabs (`web/minimax_h3_easy_f_tabs.js`)

Upstream's editor edits one document, `node.properties["minimax_h3_prompt_reference_doc"]`, and
rendering, mentions, undo, the optimizer and `buildRuntimePrompt` all read that property. The tabs
are a layer that swaps documents in and out underneath it; the editor itself is untouched.

```
node.properties["minimax_h3_prompt_tabs"] = { index, force, tabs: [{ label, field, source, optimized, optimizedMarker }] }
```

- **The live document is the truth for the shown slot** (`tabs[index][field]`). The copy inside `tabs`
  is stale until `commit()`, which runs before every switch, in `serializePromptTabs` (from
  `onSerialize`) and in `applyPromptTabsToPrompt`. Read a slot through `slotDoc()`, never directly -
  reading `tab.optimized` for the open tab is the bug waiting here.
- **What is shown is what runs.** `feature` sent "Optimized if it holds text, else Source" from two
  stacked editors; this branch has one editor and a toggle, and queues the live document. Do not
  reintroduce a hidden effective prompt: it would need `buildRuntimePrompt` to read something other
  than what the user is looking at.
- An optimizer result always lands in the Optimized slot: `beforeOptimizedPromptWrite` is the first
  line of upstream's `setPromptFromOptimizedText` (both `✦` and the `auto_optimized_prompt` ui
  payload go through it) - it commits whatever is shown and flips the field, so Source survives.
  `afterOptimizedPromptWrite` resets the undo stack, which cannot span two documents.
- `✦` with Optimized open optimizes Source: `optimizerSourceText` renders the Source slot through
  upstream's `promptTextForOptimizer` by swapping it in for the call (`withDoc`).
- In the `graphToPrompt` patch, `applyPromptTabsToPrompt` sets upstream's
  `prompt_optimizer_prompt_connected` to true while a non-empty Optimized is shown - that flag is
  what makes `_optimize_prompt_on_run` leave the prompt alone, whatever its name says - and for
  "force" sends the Source document as `prompt` plus `prompt_optimizer_force`.
  `_optimize_prompt_on_run(force=True)` then ignores the `optimize_on_run` setting and the marker,
  but still not an externally connected prompt.
- The optimization marker (`minimax_h3_auto_prompt_marker`) belongs to an Optimized slot. `commit`
  stores it as `optimizedMarker`, `load` restores or deletes it.
- **Main node only** (`promptTabsEnabledFor`): the other three editor nodes are laid out around a
  shorter editor with no room for the strip (tried, looked broken), and force / the label output are
  the main node's. Every export of the tabs module is a no-op for them. The strip is absolutely
  positioned over the editor's top padding. It holds only the tabs and **wraps onto as many rows as
  they need** (user's request, 2026-12-16: a row that scrolled left the last tabs and `+` out of reach
  in a narrow node), so its height is measured, not fixed: `applyStripHeight` (after a redraw and from
  a `ResizeObserver`) writes it to `--h3-prompt-tabs-height` on the wrap for the editor's
  `padding-top`, `getMinHeight` adds `promptTabsStripHeight(node)`, and a node whose editor is at its
  minimum is grown by the missing height (never shrunk back). A measurement taken while the wrap has
  no size is ignored: during a workflow load the strip has no width, every tab is a row, and
  LiteGraph's `_arrangeWidgets` grows the node to whatever minimum that reports. Source /
  Optimized and force are a separate element, `.h3-prompt-fields-bar`, an opaque footer under the
  editor (user's requests, 2026-12-05: beside the tabs they took the tabs' room; floating over the
  editor's corner they covered scrolled text). It takes the 24px upstream reserves as the editor's
  `padding-bottom`: fork CSS drops that padding and shortens the editor instead, so the node's height
  is unchanged and upstream's tools (z-index 3) now sit on the footer rather than over the text.
  Upstream's optimizer status owns the left of that row, so `syncPromptTabStrip` moves the
  status element into the bar; upstream reaches it by reference (`node.__h3PromptOptimizerStatus`) and
  rewrites its `className`, which is why the bar's CSS targets upstream's class. The loading / external
  dimming must not cover the whole bar: the status's cancel button is in it.
- `prompt_tab_label`: a hidden server input passed straight to the node's third output (appended last
  so saved links keep their slots; the Selected Video subclass declares its own `RETURN_TYPES`), and a
  frontend-only widget whose `value` is a getter, for name-based readers. `activePromptTabLabel` reads
  the property without creating it, because a widget can be read before `onConfigure`.
- **`feature`'s saved tabs are converted**, in `migrateLegacyPromptTabs`, called from `onConfigure`
  before upstream's `repairConfiguredWidgetValues` (which trims the widget values the old "force"
  switch is read from) and before the editor renders. That line stored a bare array of
  `{ label, source, optimized }` under the same property name plus `minimax_h3_prompt_tab_index`;
  `tabState` reads an array as "no state" and would rebuild one tab from the live document, which is
  how those prompts were once lost. A converted tab opens on Optimized when that held text - what
  the old line would have generated from.
- `isRetiredForkInputName` (`optimizer_clip`) is in `isTransportInputName`, so the socket a `feature`
  workflow saved is pruned on load instead of staying as a dead input.
- `MiniMaxH3EasySelectedVideoContext.INPUT_TYPES` builds on `super()`, so the fork's main-node-only
  inputs are filtered out there (`conditioning_extras.is_main_node_only_input`). A new fork input on
  the main node needs adding to that function, or it appears on that node as a dead socket.

## Text encoder device (`text_encoder_device.py`)

`text_encoder_device` (`default` / `cpu` / `gpu`) is an optional input, last, on `MiniMaxH3EasyLoader`
and `MiniMaxH3EasyImageLoader`. Both load through `nodes._load_text_encoder`, now a wrapper around
upstream's body (`_load_text_encoder_default`).

- **The choice is applied by replacing `comfy.model_management.text_encoder_device` /
  `text_encoder_offload_device` for the duration of the load** (`forced`), not by passing
  `model_options`: ComfyUI-GGUF's `CLIPLoaderGGUF.load_clip` takes no device and builds its own
  options, and `comfy.sd.CLIP.__init__` reads those two functions when the options have no device.
  The device is then kept in the model patcher, so nothing is needed after the load. The functions are
  process-wide, hence the lock; a text encoder another thread builds during the block (the optimizer's
  `clip` backend from the editor) would get the same device.
- The optimizer's `clip` backend does not use it on purpose: it generates text, which is not usable on
  a CPU.
- The widget's label is in `web/minimax_h3_easy_f_labels.js` (`localizeForkWidgets`, called from the
  `localizeNodeInstance` wrapper), the place for labels of fork widgets on upstream's nodes.
- **Node titles are not localized** (user's decision, 2026-12-06): the same wrapper puts the title back
  after upstream's `localizeNodeLabels` assigns it, because that assignment ran on every configure and
  undid a rename. Do not "fix" a new node's English title in a Chinese browser.

## Segment Decode encodes in process (`segment_encode.py`)

Upstream's `MiniMaxH3EasySegmentDecode._decode_streaming` pipes frames to an `ffmpeg` subprocess and
runs a second one to mux the audio. Both are replaced with PyAV (user's request, 2026-12-07).

- **`VideoWriter` has the shape of a child-process handle on purpose** (`stdin.write` / `stdin.close` /
  `stderr.read` / `wait` / `kill`): the hook is the one `return` in `start_video`, and upstream's
  loop, its error check and its cleanup are untouched. Errors come out of `write` / `close` as
  exceptions; `wait` always returns 0.
- The rgb -> yuv420p conversion is done explicitly with bicubic, which is what the ffmpeg command
  line used; leaving it to the encoder is bilinear and measurably softer in chroma.
- `mux_pcm_audio` keeps upstream's two-file design (video first, then the PCM file) because the audio
  format is not known until the first segment's audio is decoded, after its frames were encoded, and
  a stream cannot be added once the header is written. It feeds audio in step with the video packets
  so the MP4 is interleaved.
- `_segment_ffmpeg_path` is dead code left in `nodes.py` to keep the diff small. Upstream's import of
  the process-spawning module is removed (nothing used it any more). When merging upstream, a new use
  of that module or of `_segment_ffmpeg_path` is a new hook to make, not an import to restore.

## The Comfy Registry scan

Every published version is scanned with YARA rules, and a finding leaves the version `Flagged`. The
findings are at `https://api.comfy.org/nodes/H3-Easy-F/versions?include_status_reason=true`.

- **The rules match text, in every file of the archive, documentation included.** 1.4.1-mod7 was
  flagged (`python_environment_manipulation`) for the one environment-variable read in the pack, the
  `VHS_FORCE_FFMPEG_PATH` override in `_segment_ffmpeg_path`. 1.4.1-mod8 removed it and was flagged
  again for the sentence in this file that quoted the call. So: no environment-variable read or write
  anywhere in the pack, and **never spell such a call out literally** - not in a comment, a docstring,
  a README or here. Describe it in words. The same goes for anything else a malware rule would look
  for (starting a process, evaluating a string as code, decoding and running a payload).
- A finding's `line_number` can point at an unrelated line; search for its `matched_data` instead.
- `.comfyignore` (gitignore syntax, read by `comfy node publish`) keeps development-only files out of
  the archive: this file and `.claude/`. It is the second line of defence, not the first - an old
  comfy-cli ignores it - which is why the wording rule above still applies to this file.
- Do not let a merge bring the environment read back, and do not add one.

## LoRA on the bundle (`nodes_fork.py`)

`MiniMaxH3EasyBundleLora` takes and returns `MINIMAX_H3_BUNDLE` (user's design, 2026-12-06, chosen over
LoRA inputs on the Loader: changing those would re-run the Loader and reload the text encoder and VAEs).

- `_LoraBundle` **subclasses** `MiniMaxH3Bundle`, because every consumer in `nodes.py` checks
  `isinstance`. It copies the dataclass fields (the same clip / VAE objects) and overrides only
  `model_for`, which always asks the source bundle - that one owns the lazy load and the FL2VA / REF2VA
  switch - and patches what comes back with `comfy.sd.load_lora_for_models(model, None, ...)`.
- The patched clone is cached per bundle and reused while the source returns the same model object: a
  fresh clone has a new patch id and ComfyUI would re-patch the whole transformer on every run. It is
  dropped *before* asking the source when the role changes, so a Loader can free the other transformer.
- If upstream adds a field or a second model accessor to `MiniMaxH3Bundle`, check it here: fields are
  copied through `dataclasses.fields`, but a new accessor would return the unpatched model.
- Labels: `web/minimax_h3_easy_f_labels.js`.

## Voice Clean (`audio_clean.py`, `MiniMaxH3EasyVoiceClean` in `nodes_fork.py`)

Separation, de-reverb and de-noise are one network, Mel-Band Roformer, with three checkpoints run in
that order (user's request, 2026-12-30, chosen over UVR's MDX-Net / VR models: one architecture, torch
only).

- **The network is a rewrite of `models/bs_roformer/mel_band_roformer.py` from
  ZFTurbo/Music-Source-Separation-Training without `einops`, `rotary-embedding-torch` and `librosa`.**
  The parameter names are the reference's because checkpoints are loaded by name, `strict=True`. The
  `nn.Identity` entries in the `Sequential`s stand where the reference has `Dropout`: remove one and
  the indices in the key names shift. The checkpoints' `rotary_embed.freqs` keys are dropped
  (`_Rotary` recomputes them).
- **`_mel_filter_bank` is a port of librosa's and decides the layer shapes** (which STFT bins are in
  which band). Do not swap it for `torchaudio`'s: one bin on a band edge changes a shape. The user's
  venv cannot import librosa at all (numba against NumPy 2.5), which is also why it is not a
  dependency.
- **The architecture is read from the weights** (`_config_from_state_dict`): width, depth, heads,
  stems, mask-estimator depth, and stereo by matching the band sizes. What a checkpoint does not
  store is fixed: 44.1 kHz, STFT 2048 / hop 441, eight-second chunks. Not readable and not supported:
  `skip_connection`, linear-attention layers (refused), another hop.
- **`run_model` is MSST's `demix` except for where it stops**: at the first chunk that reaches the
  end, not when a chunk starts past it. See its docstring before "fixing" it back; and `overlap` is
  clamped to 2 because touching chunks leave a dereverb model with no context at each border.
- Weights are float32 and the forward runs under autocast on CUDA; an fp16 file is cast up. The STFT,
  the rotary rotation and the complex mask stay float32.
- Checked on 2026-12-30 against four published checkpoints (Kijai fp16 vocals, Sucial dereverb-echo
  v2, anvuew mono dereverb, aufr33 denoise): all load strictly, and Sucial's own example clip comes
  out 24-27 dB SNR from its published result, which is the spread between overlap settings. The
  reference code itself was not run side by side.
- anvuew's "mono" checkpoint is a stereo network trained on mono reverb; a mono input is duplicated
  for it like for any stereo model (`apply_model`).
- Models: `models/audio_separation` (registered in `nodes_fork.py`), plus `diffusion_models` files
  named `*roformer*`. The folder is not created on import.
- **The four `KNOWN_MODELS` are fetched when chosen and missing** (user's request, 2026-12-30),
  by `fetch_known_model`, at execution only - there is no route. This is the pack's one outbound
  request that does not go through `optimizer_guard.http_request`, on purpose: that allowlist is the
  owner's list of LLM servers, and here the address is a constant in the code (the Hugging Face ones
  pinned to a commit), never a value from a workflow, a setting or a request. Keep it that way: no
  URL widget, no "custom model URL" setting. Redirects are followed because both hosts answer with
  one to their storage; what is kept is decided by the size and SHA-256 in the table, checked before
  the `.part` file is renamed. Adding a model means adding its hash, taken from the host's own
  listing where it has one.
- **A known model is offered only in its own step's list** (`KNOWN_MODEL_STEPS`,
  `_voice_model_files(step)`; user's request, 2026-12-30), on disk or not and matched by file name
  whatever its subfolder, and `_voice_model_path` refuses it in another step for a prompt that did
  not come from the lists. A new entry in `KNOWN_MODELS` needs its step, or building the node's
  inputs raises a `KeyError`. Files the pack does not know stay in all three lists.
- Whether the Comfy Registry scan accepts the fetch is not known until a version with it is
  published; if it is flagged, look at the finding's `matched_data` before rewording anything.

## Testing the frontend

`web/*.js` can be exercised in a real browser without touching the user's install: start a second
ComfyUI from the same venv with `--base-directory <scratch>` (containing a `custom_nodes/<name>`
junction to this working tree), `--port 8199 --cpu --database-url sqlite:///:memory:`, and drive it
with the browser tools: build a graph with `LiteGraph.createNode`, read `app.graphToPrompt()`, click
the fork's buttons. Wait a few seconds after load before building the graph - the default workflow
loads late and replaces it. That instance writes its own `prompt_optimizer.json` into the working tree
(gitignored); delete it afterwards.

## Porting status

Complete. Everything `feature` had is here in some form, except:

- **the `optimizer_clip` node input** - dropped on purpose (user's decision, 2026-12-05); only the
  `clip_model` file variant of the `clip` format exists. Do not bring it back.
- **the two stacked prompt fields** - replaced by one editor with a Source / Optimized toggle (see
  *Prompt tabs*).
- **padding as node widgets** - replaced by the toolbar popover.
- `_has_role` additions - upstream already had them.

`feature` stays as the reference for why the optimizer backends are written the way they are
(`git show feature:CLAUDE.md`). Its tab strip was restyled there at the user's request (labels 9px ->
11px); this branch's strip starts from that size.

## Conventions

- All user-visible node/UI text is bilingual EN/ZH via the JS tables; Python error messages are English.
- Commit messages are short imperative one-liners.
