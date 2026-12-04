# Fork changes

This is a fork of [`ComfyUI-MiniMaxH3-Easy`](https://github.com/nkxx188/ComfyUI-MiniMaxH3-Easy).

[`README.md`](README.md) and [`README_CN.md`](README_CN.md) are kept identical to
upstream. Everything this fork adds or changes is documented here.

---

## Prompt tabs

The prompt editor holds **two stacked fields** — **Source** and **Optimized** —
and a row of **tabs** above them. Each tab is its own pair of prompts, so several
prompt ideas live in one node and are switched with a click.

```
[ Tab 1 ] [ ◀ Tab 2 ▶ × ] [ Tab 3 × ] [ + ]
Source
┌──────────────────────────────────────────┐
│ original text                            │
└──────────────────────────────────────────┘
Optimized ●
┌──────────────────────────────────────────┐
│ optimized text                           │
└──────────────────────────────────────────┘
```

- **Source** — the prompt you write. This is what prompt optimization reads.
- **Optimized** — the optimizer result, editable by hand like any other prompt.

Every tab keeps both fields, and all of it is saved with the workflow.

### Tabs

- `+` adds a tab and opens it (up to 20).
- Click a tab to switch to it; **double-click** its name to rename it.
- `×` deletes a tab, asking first when it still holds text. The node always
  keeps one tab, so deleting the last one empties it instead.
- `◀` `▶` on the open tab move it left or right.

### Which field is generated

Generation uses the open tab's **Optimized** field whenever it contains text,
and its **Source** field while that is empty:

| Source | Optimized | Prompt sent to MiniMax H3 |
| --- | --- | --- |
| text | empty | Source |
| text | text | Optimized |
| empty | text | Optimized |
| text | whitespace only | Source |

A small dot next to the field name marks the one that will be generated.
Clearing **Optimized** therefore returns generation to **Source**, and a tab
that never ran the optimizer always generates its original text. Only the open
tab is generated; the others are stored, not sent.

### Optimization behavior

This replaces the **Re-optimization** section of the upstream README.

`✦` always reads the open tab's **Source** field and writes the result into its
**Optimized** field. Consequences:

- Clicking `✦` again regenerates from the original text instead of rewriting a
  previous result.
- A hand-edited optimized prompt is never fed back in as the next optimizer
  input.
- If **Source** is empty, the **Optimized** text is optimized instead, so a
  prompt typed straight into that field is still usable.

Upstream instead inferred the source prompt by comparing the editor text with
the previous optimizer result; that heuristic is removed.

### Unloading the model

The prompt editor's toolbar carries an **⏏** button next to **✦** and
**</>**. It hands back whatever VRAM the configured optimizer backend is
holding, without touching the prompt:

- **GGUF** — frees this process's cached `Llama`. The model is kept loaded
  between clicks so a second optimization does not reload it, so with **Unload
  the model after use** off nothing ever frees it. Refused with a message while
  an optimization is running: closing a model llama-cpp is still generating with
  takes the process down with it.
- **OpenAI-compatible / OpenAI Responses** — asks the server to drop the
  configured model. Which request that is, is worked out from the server itself:
  LM Studio answers `/api/v1/models`, Ollama answers `/api/ps`, and neither has
  the other's route, so the probe *is* the detection. LM Studio is then told
  `/api/v1/models/unload`, Ollama is asked for a generation with `keep_alive: 0`.
  A plain OpenAI-compatible server (or a cloud endpoint) has nothing of the kind
  and says so. If the configured model is not resident, the reply names what is.
- **Text encoder with a file selected** — frees the encoder this pack loaded
  itself (see *Loading the encoder from a file* below), with the same refusal
  while an optimization is running.
- **Gemini native / Text encoder with nothing selected** — the button is hidden.
  Gemini is a cloud endpoint with nothing to free, and an encoder wired to
  `optimizer_clip` is the workflow's own model, which is ComfyUI's to unload
  rather than this pack's.

This matters here more than it would elsewhere: the optimizer's model and H3
itself compete for the same VRAM, and the optimizer runs from the editor, before
the graph is queued. This is the way to hand the card back before pressing Run.

#### Unload the model after optimizing

**OpenAI-compatible** and **OpenAI Responses** also carry a switch of that name
in the prompt optimization settings, off by default. With it on, every
optimization — from the **✦** button and from **Optimize when workflow runs**
alike — ends by doing exactly what the **⏏** button does, so the card is free by
the time the graph is queued without a click in between. It is the remote
counterpart of the GGUF format's **Unload the model after use**.

Nothing about it can fail an optimization: the prompt is already in hand when it
runs, and a server with no management route — the normal answer from a cloud
endpoint — is written to the ComfyUI log and nothing more. The switch is hidden
for **Gemini native**, **Text encoder** and **GGUF**, which is where the **⏏**
button is hidden or has its own setting.

This supersedes upstream 1.0.13's **Ollama** feature, which added a fourth
`api_format` named `ollama` and an `unload_ollama_after_optimize` setting shown
only for it. Ollama is reached here through **OpenAI-compatible**, as it always
was, and the vendor is worked out by the probe described above — so the same one
switch also frees LM Studio, and no format has to be declared to get it. A
`prompt_optimizer.json` carrying upstream's `ollama` format or its setting key
falls back to `openai` with the switch off.

### Stopping a running optimization

While a request is running, `✦` turns into a stop button (`■`). Pressing it ends
the wait immediately and leaves the prompt untouched — no error is reported,
since stopping is a choice rather than a failure. Closing the tab or removing
the node stops it the same way. A stopped **GGUF** run also unloads the model,
so the VRAM comes back rather than staying reserved for a generation nobody is
waiting for.

How much actually stops depends on the format:

- **GGUF** — generation stops mid-run, so the model releases the GPU right away.
  Loading the model and reading the prompt still run to completion first;
  llama-cpp offers no way to interrupt either, so a stop pressed during those
  phases takes effect once the first token is produced. **Describe media one at
  a time** shortens each of those phases considerably.
- **OpenAI-compatible / OpenAI Responses / Gemini** — an HTTP request already in
  flight cannot be interrupted, so the remote call finishes and may still be
  billed. Its answer is discarded.
- **Text encoder (clip input)** — no stop button, because it runs inside the
  workflow; use ComfyUI's own cancel instead.

Reading the connected references — whole files base64'd, every video decoded and
re-encoded frame by frame — happens on a worker thread rather than on ComfyUI's
event loop, so the stop button is answered immediately even during that phase
and the run ends as soon as it is done. Before, that work blocked the server and
a stop pressed while it ran did nothing until it finished.

This supersedes the stop button upstream places in the status strip. That one
only aborts the browser's fetch; it never tells the server, so a local GGUF run
would keep generating on a released-looking GPU. There is deliberately just the
one control, on `✦`.

### Editor details

- `@` media references, `#` dialogue blocks, and the `</>` raw prompt view work
  in both fields.
- Undo/redo is per field and restarts when you switch tabs, because one history
  stack cannot span two documents.
- An external `STRING` link on the `prompt` input still overrides both fields.
  No field is marked as generated while that link is connected.
- Tabs are disabled while an optimization request is running.
- Labels follow the existing localization: English, or Chinese in a Chinese
  browser.
- The open tab's name is readable from other nodes as a hidden widget,
  `prompt_tab_label`. It is there for tools that look widgets up by name —
  for example `%MiniMaxH3Easy.prompt_tab_label%` in
  [ComfyUI-PromptPalette-F](https://github.com/id-fa/ComfyUI-PromptPalette-F)'s
  *Node Value Template* — so a filename can carry the tab it was generated
  from. It is read-only and is not saved with the workflow.
- The same name is also a third node output, `prompt_tab_label` (`STRING`,
  after `model` and `h3_context`), carrying the tab that was open when the
  workflow was queued. It is empty for an API run made without the editor.
  Because the name is part of what the node receives, renaming the open tab
  counts as a change and the node runs again on the next queue.

### Compatibility

- Workflows saved before this change load their prompt into the first tab's
  **Source** field, so their generated prompt is unchanged. Prompts stored by
  the earlier two-tab version of this fork migrate into the first tab as well.
- The node's `prompt` widget value is kept equal to the prompt that would
  actually be generated, so the workflow still executes correctly if the web
  extension is disabled.
- Stored in the node properties:
  - `minimax_h3_prompt_tabs` — the tabs, each with a label and both documents.
  - `minimax_h3_prompt_tab_index` — the open tab.
  - The upstream `minimax_h3_prompt_reference_doc` property is read once for
    migration and then removed.
- The editor needs noticeably more height than upstream's single box (a tab row
  plus two labelled fields), so existing nodes grow to that minimum on load.

### Scope

Frontend only — `web/minimax_h3_easy_f_ui.js`. No Python node, input, or output
changed, so a browser refresh is enough to pick this up; no ComfyUI restart is
required.

---

## Prompt optimization with a local text encoder

**Prompt optimization settings → API format** gains a choice next to the HTTP
ones upstream provides (OpenAI Compatible, OpenAI Responses, Gemini Native):

> **Text encoder (clip input)**

It rewrites the prompt with a text encoder connected to the node instead of an
HTTP API, so no API URL, API key, model name, or network access is involved.

### The `optimizer_clip` input

The main node gains an optional **`optimizer_clip`** (`CLIP`) input, kept
separate from the H3 model bundle on purpose: it is the LLM that rewrites the
prompt, not one of the H3 generation models.

Connect an LLM-backed text encoder — the same kind ComfyUI's built-in
**Generate Text** node takes, e.g. a Gemma encoder from `CLIPLoader`. Generation
uses the standard ComfyUI pipeline (`clip.tokenize` → `clip.generate` →
`clip.decode`), so any encoder that node accepts works here. A plain CLIP that
cannot generate text raises a clear error instead of failing silently.

### Connected media

**Read connected media** works here as it does for the HTTP formats: with the
switch on the media wired to the node reaches the encoder, with it off only the
prompt text is sent.

It gets there as text. With the switch on, each connected asset is described by
the same encoder in **its own pass**, and the descriptions are then handed to the
prompt-writing pass as text:

```
=== CONNECTED MEDIA ===
<Picture 1>: a woman in a red coat standing under a shop awning, overcast daylight...
<Video 1>: a dog running left to right across wet asphalt, handheld camera following...
<Audio 1>: heavy rain with distant thunder, no speech
```

A text encoder exposes a single slot per modality, which makes sending a whole
H3 reference set at once lossy: images have to share one batch (so mismatched
sizes get stretched), a video channel can shadow the reference images entirely,
and only one audio clip fits. Describing one asset at a time removes all three
limits, and the final prompt-writing pass runs on text alone.

- Every description is labelled with the name the prompt itself uses — the
  resolved `<Picture N>` / `<Video N>` / `<Audio N>` tag in Reference Video mode,
  or `the first frame` / `the last frame` in I2V and first/last-frame mode — so
  the prompt writer can tie a detail to the right reference.
- A modality the encoder has no channel for is skipped rather than guessed at,
  and the guide's media evidence rule is told how many descriptions exist, so
  unlisted references are never invented.
- Video is sampled before it reaches the encoder, with the same rule as the
  chat formats (see *Video reference frames* below), capped at 8 frames through
  a native video channel and 12 stills in total otherwise.
- Each description is capped at 256 tokens, or `clip_max_length` when that is
  lower.

### Loading the encoder from a file

The settings popup also has a **Text encoder** dropdown listing the
`.safetensors` / `.sft` files under `models/text_encoders`. Picking one makes the
pack load that file itself, through `comfy.sd.load_clip`, and run it as the LLM —
no loader node, no wire. It is loaded **without a clip type**: a type selects an
image model's conditioning variant of the encoder, and the untyped wrapper is the
one built to generate text. A file ComfyUI cannot generate with (a plain CLIP or
T5) is refused with a message naming the kinds that work (Qwen3-VL, Qwen3.5,
Gemma).

The `optimizer_clip` input is still there, and the two combine like this:

| `optimizer_clip` | **Text encoder** setting | `✦` in the editor | When the workflow runs |
| --- | --- | --- | --- |
| connected | *None* | reports that it runs with the workflow | the connected encoder |
| connected | a file | optimizes now, with the file | the connected encoder |
| empty | a file | optimizes now, with the file | the file |
| empty | *None* | asks for one or the other | prompt used as typed, warning logged |

A connected encoder wins during execution because it is already part of that
workflow's memory plan. With a file selected `✦` works like it does for the GGUF
format, including the stop button: ComfyUI's `generate` takes no stop callback,
so the pack stops it the way ComfyUI's own Cancel button would, through the
interrupt flag every kernel checks — only while no workflow is running, since the
flag is global. Stopping releases the encoder.

- **Refused while a workflow is running.** ComfyUI's model management has no
  lock, and loading a model from the editor's request next to the executor races
  over the same VRAM bookkeeping. Optimize before queueing, or let the run do it.
- **Keep Max generated tokens near the size of a prompt** (the default `1024` is
  plenty; an H3 prompt is a few hundred tokens). ComfyUI allocates the encoder's
  KV cache for *prompt + Max generated tokens* up front, so a value in the tens
  of thousands adds gigabytes of VRAM on top of the weights for nothing.
- A Qwen3 encoder decodes through CUDA graphs that ComfyUI captures on the first
  run and normally discards after each node. This pack generates several times
  per run (one description per asset, then the prompt) and discards them itself
  after every call — without that, the second generation writes into the first
  one's freed KV cache and the whole ComfyUI process aborts with
  `scatter gather kernel index out of bounds`. If you ever see that message, it
  is not out-of-memory; report it.
- The encoder stays loaded between clicks, registered with ComfyUI's model
  management like any other model, so ComfyUI offloads it when H3 needs the
  room. **Unload the model after use** (shown once a file is selected) and the
  toolbar's **⏏** free it explicitly.
- **Read connected media** works from the editor too. The references are read
  from their files, exactly as for the HTTP and GGUF formats, shrunk to 1 MP
  (see "Reference images are shrunk to 1 MP for the optimizer"), and then
  described one asset at a time as below. A video is
  the stills it was sampled into, described as one clip with their timestamps.
  Audio has no file-based path to a text encoder and is skipped, not guessed at.

### When it runs

An encoder wired to `optimizer_clip` only exists while the graph is running, so
with no file selected `✦` cannot use it at edit time. Clicking `✦` then reports
when optimization will happen instead of sending a request.

Optimization runs **while the workflow executes**, and follows the same rule as
the prompt fields:

- It runs only while the open tab's **Optimized** field is empty.
- The result is used for that run and written back into that field, so the next
  queue reuses the stored text instead of regenerating it.
- To optimize again, clear the **Optimized** field and queue the workflow.

In **Reference Video** mode the optimization happens after `@` references are
resolved, so the encoder sees the official `<Picture N>` / `<Video N>` /
`<Audio N>` tags and its output goes straight to the H3 tokenizer.

Sampling is disabled, so the same prompt and encoder produce the same result on
every run.

### Settings

In this mode the settings popup hides the API URL, API key, and model rows and
shows instead:

- **Text encoder** (`clip_model`, default *None*) — see *Loading the encoder
  from a file* above.
- **Max generated tokens** (`clip_max_length`, default `1024`, range
  `16`–`32768`).
- **Unload the model after use** (`clip_unload_after`, default off) — only once
  a file is selected.

**Read connected media** stays visible and applies to every format, as does
**Video reference frames** (see *Reference videos over a chat API* below) once
it is on. All of these are stored in the same shared `prompt_optimizer.json`.

### Notes and limits

- The system prompt is the full H3 Prompt Guide bundle (roughly 18–45 KB of
  text depending on mode and selected scene guide). Local generation is
  therefore noticeably slower than an API call, and small encoders may follow
  the guide loosely. Selecting the **General only** Prompt Guide keeps it
  shortest.
- If this format is selected but nothing is connected to `optimizer_clip` and no
  file is selected, the prompt is used as typed and a warning is logged; the run
  is not failed.
- **Read connected media** costs one extra generation pass per connected asset,
  and decodes reference videos a second time (once for the encoder, once for
  H3's own conditioning). Leave it off if the workflow has many references and
  the prompt does not need them.
- A run started through the API without the web extension has no prompt-field
  state, so it optimizes on every run (the hidden `prompt_needs_optimization`
  input defaults to `true`).
- Requires a ComfyUI build whose `CLIP` object exposes `generate` / `decode`
  (the same requirement as the built-in **Generate Text** node).

### Scope

`nodes.py` and `web/minimax_h3_easy_f_ui.js`. This one adds a node input, so
**ComfyUI must be restarted**, not just refreshed.

---

## Prompt optimization with a GGUF model

**Prompt optimization settings → API format** gains a second local choice:

> **GGUF (llama-cpp-python)**

It rewrites the prompt with a GGUF model loaded through
[llama-cpp-python](https://github.com/abetlen/llama-cpp-python), so no API URL,
API key, or network access is involved. Unlike the text encoder format, the
model is loaded by the node itself, so `✦` works immediately in the editor —
nothing has to be queued.

### Models

Any `.gguf` under **`models/text_encoders`** or **`models/LLM`** is offered,
including subfolders and any extra roots `extra_model_paths.yaml` maps to those
keys. These are the same folders
[ComfyUI-QwenVL-F](https://github.com/id-fa/ComfyUI-QwenVL-F) scans, so a model
installed for one is found by the other.

`llama-cpp-python` is **not** installed by this node. If it is missing, the
optimizer says so instead of failing obscurely.

### Settings

Selecting this format replaces the API rows with:

- **GGUF model** — the file to load, from the scan above.
- **Vision projector (mmproj)** — `Auto` picks the first `*mmproj*.gguf` sitting
  next to the model; `None` disables vision; or name a file explicitly. Only
  used when **Read connected media** is on.
- **Context length** — `n_ctx`, default `16384`. The H3 Prompt Guide bundle is
  large (roughly 18–45 KB depending on mode and scene guide), so a small context
  will truncate it.
- **GPU layers** — `n_gpu_layers`, default `-1` (all layers on the GPU).
- **Max generated tokens** — shared with the text encoder format.
- **Unload the model after use** — frees it as soon as the prompt comes back,
  instead of keeping it resident for the next click. A **stopped** run unloads
  the model regardless of this setting.
- **Describe media one at a time** — see below. Only shown while **Read
  connected media** is on.

The model stays loaded between optimizations and is released automatically when
any of these settings change, or on demand with the **⏏** button described
below.

### Reasoning models

The optimizer's answer becomes the H3 prompt verbatim, so thinking is always
switched off — there is no toggle for it:

- Qwen-family models get the inline `/no_think` switch.
- For the GGUF format the switch is set **inside the model's own chat
  template**: a turn without media is rendered through llama-cpp's Jinja
  formatter over the GGUF's `tokenizer.chat_template` with
  `enable_thinking = false` and `reasoning_effort = low` prepended, so it
  works on every llama-cpp-python build. llama-cpp-python 0.4.x has no
  `chat_template_kwargs` argument at all; earlier versions of this pack sent
  it, got a `TypeError`, retried without it and ran with the model's default,
  which for Qwen3.5 is *thinking*. A Qwen3.5 GGUF then spent the whole answer
  length reasoning ("The model spent all N tokens reasoning…") however large
  N was set. A turn *with* media goes through the vision chat handler, which
  renders its own template and is constructed with whichever switch its class
  declares (`enable_thinking=False` on 0.4.x, `force_reasoning=False` on the
  older Qwen handlers). The handler family is chosen from the filename, and
  `qwen3.5` / `qwen3.6` / … pick the Qwen3.5 handler rather than the Qwen3-VL
  one, whose template has no switch to turn. A name containing `bonsai`
  (Prism ML's Ternary Bonsai: the unnumbered one is a ternary quantization of
  Qwen3.6, Bonsai 2 / 2.5 of Qwen3.8) is treated as Qwen3.5-family too: it
  never says `qwen`, so it used to fall through to the LLaVA handler and the
  thought leaked whole.
- The HTTP formats carry `chat_template_kwargs.enable_thinking=false`, which
  newer Qwen templates read instead of `/no_think`. OpenAI-compatible servers
  (llama.cpp, vLLM, SGLang, LM Studio, Ollama) read the same field; Gemini
  gets `thinkingConfig.thinkingBudget=0` instead.
- The same request (and the GGUF template prefix) also carries
  `reasoning_effort=low`. Qwen3.8
  replaced the on/off switch with a depth and defaults it to `xhigh`, which is
  enough to spend an entire answer on the thought; `low` is the shallowest value
  its template accepts (`none` is not one of them). It is sent *in addition to*
  `enable_thinking`, since older templates only read that one, and a template
  that does not know the variable ignores it.
- An endpoint that rejects that unknown field (400/404/422) gets the request
  again without it, so a stricter API still answers. A llama-cpp build whose
  signature lacks the argument never receives it; the template prefix covers
  it.
- Gemma 4 (12B and larger) reads `enable_thinking` in its template and its
  0.4.x chat handler takes the same flag; the E2B/E4B variants do not think in
  the first place. On older llama-cpp builds the Gemma handler has no switch
  and relies on the cleanup below.
- Turn markers (`<|im_end|>`, `<end_of_turn>`, …) are passed as stop strings.
- Whatever a model emits anyway is cleaned up: everything up to and including
  the **last** closing `</think>` / `</thinking>` / `</reasoning>` is removed.
  The closing tag alone is enough on purpose — most Qwen chat templates
  *pre-open* `<think>` in the assistant turn, so the response starts with bare
  reasoning prose and the opening tag never appears in it. Harmony-style
  `<|channel|>final<|message|>` markers are handled the same way. An answer that
  is *only* an unterminated thought counts as empty and reports an error rather
  than feeding half a thought into the prompt. For the GGUF format that error
  now says what happened — the model spent the whole budget reasoning and never
  reached an answer — because "raise the answer length" is something the user
  can act on, and "empty" is not.

The same cleanup applies to the HTTP and text-encoder formats, so a reasoning
model behind an OpenAI-compatible endpoint cannot leak its thoughts either. The
text-encoder format additionally passes `thinking=False` to the tokenizer.

The **OpenAI Responses** format is the one place where the reasoning does not
arrive as text to clean up but as structure: a `reasoning` output item ahead of
the `message`, and — on vLLM, llama.cpp, LM Studio and similar servers — a
`reasoning_text` part *inside* the message's `content` next to the
`output_text` part. The reply parser used to read every `text` it found there,
so both parts came out joined, thought first, as the optimized prompt. It now
reads only `output_text` parts (and untyped `text` parts, for servers that omit
the type) and skips `reasoning` items and `reasoning_text` / `summary_text`
parts by type. **Restart ComfyUI.**

Reasoning that carries **no marker at all** ("Here's a thinking process: 1.
Analyze user input…" as plain text) cannot be separated from the prompt —
nothing says where it stops. If a model leaks like that despite the switches,
use its non-thinking variant.

### Connected media

**Read connected media** attaches the connected media exactly as the
OpenAI-compatible format does, since llama-cpp takes the same message shape:
images as-is, reference videos as sampled frames (see *Reference videos over a
chat API* below). This needs a multimodal GGUF **and** its mmproj projector; the
handler is chosen from the model's filename (Qwen3.5+ and Bonsai, Qwen3-VL, Qwen2.5-VL,
Gemma, MiniCPM, LLaVA) against whatever the installed build provides
(`llama_cpp.llama_multimodal` on 0.4.x, `llama_cpp.llama_chat_format` before).
The family matters beyond vision: a Qwen3.5 file handed the Qwen3-VL handler
renders through a template with no thinking switch and reasons through the
whole answer length.
With no projector resolved, the prompt is optimized from text alone and a
warning is logged.

Audio references are not sent — llama-cpp has no channel for them.

### Describe media one at a time

**Describe media one at a time** switches the GGUF format to the same two-stage
shape the text encoder uses: each connected asset is described in its own pass,
and the prompt-writing pass then receives those descriptions as text with no
image attached.

```
=== CONNECTED MEDIA ===
<Picture 1>: a woman in a red coat standing under a shop awning, overcast daylight...
<Video 1>: a dog running left to right across wet asphalt, handheld camera following...
```

Each description is labelled with the tag the prompt itself uses, capped at 256
tokens, and produced with a two-line system prompt rather than the whole H3
Prompt Guide.

A reference video is described from its sampled frames as **one** asset. Audio
is skipped: llama-cpp has no channel for it at all. Every skip is named in the
log rather than passing silently.

Why this helps a local model in particular:

- **It responds to the stop button.** Attaching the whole reference set behind
  the full guide makes one very long prompt-evaluation phase, and nothing in
  llama-cpp can interrupt that — the editor looks frozen. Split up, every phase
  is short, and cancelling lands between assets as well as inside generation.
- **It fits in the context.** Media and the guide compete for `n_ctx` in a
  single request; separately, neither pass is close to the limit.
- **Attention is not divided.** The describing pass sees one asset and one
  instruction; the writing pass sees text only.

The cost is one extra generation per asset. With one image and a fast model the
combined format is often quicker anyway, because nothing has to evaluate a
guide-sized multimodal prompt.

It is **off by default**, so an existing setup keeps sending media with the
prompt.

The describing pass has a token budget of its own. A model whose reasoning
**cannot be switched off** — Gemma has no `/no_think`, and on llama-cpp builds
before 0.4 its chat handler has no switch — spends that budget on the thought,
and an output cut off
mid-thought contains no description at all, since the closing marker never
arrives. Gemma-family models therefore get extra headroom on top of the 256
tokens (separate from the answer length, because it pays for text that is
discarded anyway).

Any other model that keeps thinking anyway gets the same headroom the moment it
costs a description: a vision chat handler renders its own chat template, so
nothing sent with the request reaches the model on that path, and where the
handler class has no constructor switch the budget is the only thing left. The
first asset lost to an unterminated thought
is retried with the headroom, and the rest of the run keeps the raised budget,
so only one pass is paid for the discovery.

If every description fails regardless, the run does **not** pretend no media was
connected: it logs a warning and falls back to attaching the media to the
prompt request, the way the format does when this switch is off.

### Scope

`nodes.py` and `web/minimax_h3_easy_f_ui.js`. Adds
`GET /minimax_h3_easy/gguf_models` for the model dropdown. Python changed, so
**restart ComfyUI**.

---

## Reference videos over a chat API

This applies to the **OpenAI-compatible** and **GGUF** formats, which speak the
chat-completions message shape. That shape has no video part, so upstream simply
dropped every reference video: with **Read connected media** on, a workflow
built around a video reference optimized its prompt as if nothing were attached.

A reference video is now sampled into stills and sent as those:

- **Candidates at 1 fps**, from which the **first frame**, the **last frame**
  and the frames that changed most are kept. How many in total is the **Video
  reference frames** setting below; the default is 4.
- **Long side capped at 768 px**, re-encoded as JPEG.
- Frames are **seeked, not decoded in sequence**, so a long reference video
  costs one seek per second rather than a full pass. Each seek then decodes
  forward to the frame actually asked for, because a seek only lands on the
  keyframe before it — without that, whole seconds collapse onto the same
  picture and there is no change left to measure. Files that report no duration
  or refuse to seek fall back to a strided sequential decode.
- Uses PyAV, which ComfyUI already requires. Without it, videos are skipped and
  a warning is logged, as before. Change is measured with Pillow, which ComfyUI
  already requires too, so there is still no new dependency.

Gemini is unaffected: it takes video natively, so the file is sent whole. (An
oversized video that cannot be inlined falls back to frames there too.)

### Video reference frames

**Video reference frames** (`video_sample`, **2**–**12**, default **4 frames**)
is how many stills one reference clip becomes. It appears in the settings popup
whenever **Read connected media** is on, and applies to every format.

Which frames those are is not an even split:

1. The clip is sampled at **1 fps** to get the candidates.
2. The **first** and the **last** candidate are always kept — where a reference
   clip starts and where it ends is what it is judged by.
3. The remaining budget (the setting minus those two) goes to the candidates
   that differ most from the frame before them, measured as the mean absolute
   difference of a small grayscale thumbnail.
4. The kept frames are sent in chronological order, **with their timestamps**
   (see *Telling the model what it received* below) — unevenly spaced frames
   presented as an even sequence would misstate the pacing of everything
   between them.

That last step is the point of the change. Evenly spaced frames spend the whole
budget on a shot that holds still and then walk straight past the cut, the
gesture or the camera move in the middle; scoring the change puts the frames
where something actually happens.

The candidate set itself is capped at **180 frames** (and spread evenly beyond
that), because every candidate costs a decode and a JPEG encode. A file whose
duration cannot be read falls back to a strided sequential decode rather than to
no frames at all.

The **local text encoder** format uses the same rule — it already has the
decoded frames, so it counts by frame index instead of seeking — but its own
limits still apply on top of it: that path runs in the same VRAM as the H3
model, so a video sent on a dedicated video channel keeps its 8-frame ceiling
and the stills of all references together keep their 12-frame one.

### Telling the model what it received

Several frames of one clip look exactly like several unrelated images. The
system prompt now ends with a manifest naming every attached part:

```
Actual media references attached to this request: 2.
Attached media parts, in order:
- <Picture 1>: 1 image
- <Video 1>: 4 still frames from one video clip, sampled at 0.0s / 5.0s / 6.0s /
  10.0s of a 10.0s clip. The spacing is uneven, so read the timestamps rather
  than assuming a constant interval. They are that single video reference, not
  separate images.
```

The timestamps are there because the selection above is deliberately uneven.
"In chronological order" was enough while the frames were evenly spaced; it is
not any more. `0.0s / 5.0s / 6.0s / 10.0s` is a shot that holds for five seconds
and then cuts — read as four equal steps, that becomes a slow continuous move
that never happened. The same line is given to the per-asset describe passes
(GGUF and text encoder), which see one clip at a time. A file whose duration
cannot be read falls back to the old wording rather than inventing times.

This also fixes a smaller problem that predates the video change: the model used
to receive an unlabelled pile of images with no way to tell which `<Picture N>`
each one was. The count is now **references**, not parts, so a sampled video
counts once.

### Scope

`nodes.py` and `web/minimax_h3_easy_f_ui.js`. Python changed, so **restart
ComfyUI.**

---

## Reference video soundtracks

Upstream's node takes a reference video's soundtrack as its own `AUDIO` input,
so its length is the user's choice. This fork reads the soundtrack out of the
connected `VIDEO` instead, which made it the one part of a reference video that
was **not** truncated to the generated length.

A reference video is now trimmed as a whole: its soundtrack is cut to the same
duration as the frames that survive the `5 + 17n` snap. Two consequences:

- Picture and sound stay aligned. A 60-second clip used for a 5-second
  generation no longer contributes 60 seconds of audio against 5 seconds of
  video.
- It no longer runs out of VRAM. The H3 audio VAE needs roughly **0.12 GB per
  second** of audio at 32 kHz (plus about 0.4 GB fixed), so a full-length
  soundtrack could ask for more memory than the whole generation.

Standalone `AUDIO` references are left untouched — their length is deliberate.

### The confusing error this replaces

When the audio VAE ran out of memory, ComfyUI retried the encode with its 2D
image tiler, which cannot take a 3D waveform, and the run died with:

```
IndexError: tuple index out of range
  File "comfy/sd.py", line 1105, in encode_tiled_
```

That names neither audio nor memory. The encode now reports the real cause and
the audio length instead, and logs the length of every reference soundtrack it
encodes.

### Scope

`nodes.py` only. **Restart ComfyUI.**

---

## "Optimize when workflow runs" and the local formats

Upstream 1.0.11 added an `optimize_on_run` switch to the prompt optimization
settings: when it is on, `MiniMaxH3Easy` rewrites the prompt over HTTP as part
of executing the node, and reports the result back to the editor.

This fork adds two local `api_format`s that upstream does not have — `clip` and
`gguf` — and neither of them has an API URL. Upstream's run-time path calls
`_optimizer_http_json` unconditionally, so with a local format selected it would
POST the request to whatever URL happened to be left in the shared settings.

In this fork `_optimize_prompt_on_run` therefore returns the prompt untouched
unless `api_format` is one of `OPTIMIZER_HTTP_FORMATS`, and the settings modal
hides the switch while a local format is selected. The local formats keep the
paths they already had:

| `api_format` | Where the prompt is optimized |
| --- | --- |
| `openai`, `responses`, `gemini` | The `✦` button, and `optimize_on_run` if it is on |
| `gguf` | The `✦` button (llama-cpp runs in the editor route) |
| `clip` | While the workflow runs, from `MiniMaxH3Easy.generate` |

This supersedes upstream's description of "Optimize when workflow runs" as
applying to every configured format.

### Scope

`nodes.py` and `web/minimax_h3_easy_f_ui.js`. **Restart ComfyUI and hard refresh.**

---

## Force optimize on run, and the settings button

Two changes to the rows under **Advanced options**.

### Force optimize on run

Normally a tab whose **Optimized** field already holds text is generated as it
is: the run-time optimizers only fire while that field is empty (`clip`), or
while the marker says the prompt is not their own output (`optimize_on_run`).

The new **Force optimize on run** toggle (`prompt_optimizer_force`, saved with
the node, off by default) makes every queue optimize again:

- the **Source** field is sent, not the Optimized one, so each run rewrites the
  original prompt instead of its own previous output (if Source is empty the
  Optimized text is sent);
- the result replaces the Optimized field of the open tab, as a run-time
  optimization always did;
- the node re-executes on every queue while the toggle is on, including with an
  otherwise unchanged graph — that is the point of it, and the cost.

It works with every configured format, and does not need the global "Optimize
when workflow runs" setting:

| `api_format` | With the toggle on |
| --- | --- |
| `openai`, `responses`, `gemini` | Optimized over HTTP during the run |
| `gguf` | Optimized with llama-cpp during the run (the one case where GGUF runs outside the `✦` button); ComfyUI's Cancel stops it |
| `clip` | Optimized by the wired `optimizer_clip` or the `clip_model` file, as before, but regardless of the Optimized field |

If the settings are incomplete the prompt is generated as typed and the console
says why. A prompt that arrives through a connected `prompt` input is not
rewritten by the HTTP and GGUF formats, as before.

### Optimizer settings is a button

Upstream opens the settings dialog with a boolean switch that flips back to
`false` by itself. The frontend now replaces that row with a button of the same
name. The `prompt_optimizer_settings` input still exists on the server and is
still always sent as `false`, so saved workflows and API prompts are unaffected.

This supersedes upstream's "set **Optimizer settings** to `true`" instruction
and its "Optimizer settings popup switch" entry: click the button instead.

### Scope

`nodes.py` and `web/minimax_h3_easy_f_ui.js`. **Restart ComfyUI and hard refresh.**

---

## Reference images are shrunk to 1 MP for the optimizer

The node's **Reference size** only sizes what H3 conditions on. The prompt
optimizer never read it, and saw each reference image at whatever size it came
in: the HTTP and GGUF formats were sent the file as it was, and a text encoder
running inside the workflow got the full-resolution tensor.

Every optimization path now shrinks a reference image to at most 1 megapixel
(1024 × 1024 in area) before the model sees it — one uniform scale factor, no
cropping, never enlarged:

| Path | What changes |
| --- | --- |
| `openai`, `responses`, `gemini`, `gguf` (the `✦` button, run-time, forced) | A file above 1 MP is resized and sent as JPEG; a file that already fits is still sent byte for byte |
| `clip` from the editor (`clip_model`) | Same files, so the same rule; the earlier 1024 px long-side cap is gone, which lets a wide image keep its full megapixel |
| `clip` while the workflow runs | The image tensor is resized before the describe pass |

This is independent of **Reference size** on purpose: 1.5K or 2K is for H3's
VAE, and is more than a vision model needs to describe a picture. Generation
is unaffected — H3 still gets the image at the size that setting asks for.

A resized file is also exempt from the 32 MB embed limit, since it is no longer
that file. Reference *videos* are unchanged: their sampled stills were already
capped at 768 px on the long side.

### Scope

`nodes.py` only. **Restart ComfyUI.**

---

## Media Bridge references

Upstream 1.0.12 added the **MiniMax H3 Easy Media Bridge** node: instead of
dragging media onto the main node's single `Media` input and letting the
frontend keep an ordered list of virtual links, an API-friendly workflow wires
each asset into a numbered `image_N` / `video_N` / `audio_N` slot on the bridge,
and the bridge hands the main node one `media_bundle`.

A bridged node therefore has **no virtual media links at all**. Two of this
fork's features read that list, and both were blind to a bundle:

- **`@` mentions.** The picker had nothing to offer, and any mention already in
  the prompt was reported as disconnected. Generation emitted
  `__MINIMAX_H3_UNRESOLVED_REF_…__` for media that was plainly connected.
- **Prompt optimization.** The request carried an empty resource list, so the
  optimizer was told no media was attached and — reasonably — wrote a prompt
  about nothing.

Both now read `effectiveMediaLinks()`, which returns the virtual links as
before, or, when a Media Bridge holds the `Media` input, the media that bridge
packs. The order is the one `MiniMaxH3EasyMediaBridge.pack` walks — image, then
video, then audio, bounded by the count widgets and skipping the slots it hands
the server as `None`. That order is what makes it work: `pack` numbers the
bundle's items `1..n` in exactly that sequence, and `__MINIMAX_H3_REF_n__` is
resolved against those numbers, so a mention points at the same asset whichever
transport carried it.

A source the prompt no longer holds (muted, bypassed) reaches `pack` as `None`
and shifts the rest of the bundle down; `graphToPrompt` drops it from the
mention order for the same reason.

Because the main node's own connections never change when media is wired into
the bridge, the bridge node's connection and count changes now refresh the
editor's mention chips.

What is unchanged: the bridge still carries the media, `media_N` is still not
emitted for a bridged node, and `MiniMaxH3Easy._collect_media` unpacks the
bundle exactly as upstream wrote it.

### Media Switch

Fork-only node: **MiniMax H3 Easy Media Switch**. It has five `media_bundle_N`
inputs and one `media_bundle` output, and passes on the **first input whose
bundle holds any media**. Muted and bypassed sources are skipped.

It exists for switching between I2V / first-last-frame and reference mode
without rewiring. Switching the mode on the main node drops the virtual media
links the new mode has no room for, and a single Media Bridge holding a
reference set is refused in image mode (two images at most, no video or audio).
With the switch, each set gets its own Media Bridge, both stay wired, and the
set is chosen by bypassing the group the other bridge is in:

```
[group A: images → Media Bridge] ─┐
                                  ├─→ Media Switch ─→ Media (MiniMax H3 Easy)
[group B: refs   → Media Bridge] ─┘
```

- With several active inputs the lowest-numbered one wins.
- With none, the output is an empty bundle and the main node runs as
  text-to-video.
- `@` mentions, prompt optimization and the per-image padding rows follow the
  bundle the switch currently passes on, and are refreshed when a group is
  bypassed or re-enabled.
- Switches can be chained.
- The inputs accept any type on purpose: ComfyUI resolves a bypassed Media
  Bridge by passing one of its own inputs through, so the switch can be handed a
  bare image where a bundle was wired. Anything that is not a bundle is ignored.

### Scope

`web/minimax_h3_easy_f_ui.js` only. **Hard refresh the browser.**

---

## LoRA trigger words

The main node has an optional **`trigger_words`** input (shown as *LoRA trigger
words*). It is a socket only — connect any `STRING` output, typically the
trigger-word output of the node that loads the LoRA. Upstream has no equivalent;
this does not supersede any upstream section.

- Entries are separated by commas or newlines (`,` `，` `、` also work) and
  de-duplicated case-insensitively.
- The missing entries are **prepended** to the prompt as `word, word, prompt…` —
  the position LoRA captions are trained on.
- An entry the prompt already spells out (whole word or phrase, any case) is left
  where you wrote it and not added again, so placing a trigger by hand inside a
  sentence still works.
- Nothing connected, or an empty string, changes nothing.

### Where it happens

The words are inserted **last**, right before the prompt is tokenized — after
`@` references were resolved and after any prompt optimization (the
"optimize when workflow runs" HTTP pass and the text-encoder format alike). Two
consequences, both deliberate:

- An optimizer never sees the trigger words, so it cannot reword or drop them.
- They are never written back to the editor. The *Optimized* field and the
  `prompt` widget keep showing the prompt without them, and swapping the LoRA
  swaps the trigger words without leaving the old ones baked into a tab.

Because nothing in the editor shows the final prompt, the insertion is logged to
the ComfyUI console: `MiniMax H3 Easy: inserting trigger words into the prompt: …`.

In reference mode a prompt that starts with soundtrack provenance lines
(`<Audio 1> is the synchronized audio track of <Video 1>.`) gets the trigger
words in front of those lines as well.

### Scope

`nodes.py` (`_trigger_word_list`, `_insert_trigger_words`, `_with_trigger_words`)
and one slot label in `web/minimax_h3_easy_f_ui.js`. **Restart ComfyUI and hard
refresh.** Workflows saved before this change load unchanged; the new socket
simply appears unconnected.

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

`nodes.py` (`_optimizer_request_problem`, `_public_prompt_optimizer_config`,
`_update_prompt_optimizer_config`) and `callPromptOptimizerRoute` in
`web/minimax_h3_easy_f_ui.js`. **Restart ComfyUI and hard refresh** — an old
page against a new server has no token and every `✦` would be refused. Scripts
that called these routes directly must fetch the token first.

---

## Where the optimizer may send a request

The section above decides *who* may call the routes. This one decides *where*
the server may connect once called, which is not the request's choice either.
`POST prompt_optimizer_settings` sets `api_url`; `✦`, "Optimize when workflow
runs" and `⏏` then send the API key, the prompt and the references there and
hand the reply (or the first 1000 characters of the error) back. Whoever reaches
that route therefore picks where this ComfyUI process connects and reads the
answer — a server-side request forgery, the finding the Comfy Registry raised
against `ComfyUI-LLM-Widget` over the same shape of route. The fix is the same
one: an owner-held allowlist outside every route and workflow.

A request to an HTTP backend (`openai`, `responses`, `gemini`) is only sent to a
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
  names the file. Only the three HTTP formats are checked at save time, so a
  stale URL left under `gguf` or `clip` blocks nothing.
- Every outbound request goes through one function that checks the destination
  again right before sending, so a check cannot be skipped by a new caller.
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

`nodes.py` (`OPTIMIZER_DEFAULT_ALLOWED_API_URLS`, `_optimizer_url_origin`,
`_optimizer_allowed_origins`, `_optimizer_destination_problem`,
`_optimizer_http_request`, `_update_prompt_optimizer_config`), the API URL hint
in the ⚙ dialog in `web/minimax_h3_easy_f_ui.js`. **Restart ComfyUI and hard
refresh.** If your API URL is not one of the defaults above, the next save and
the next `✦` will tell you to add it to the file.

---

## Request timeout for the HTTP formats

An optimization over `openai`, `responses` or `gemini` used to be cut off after a
fixed time: 600 s from the `✦` button and 120 s when "Optimize when workflow
runs" did it. A reasoning model behind a slow endpoint, or a large set of
references, can legitimately need longer, and the only symptom was a request
that "failed" with a bare `Read timed out`.

The limit is now the **Request timeout (seconds)** field in the ⚙ dialog, shown
for the three HTTP formats (`http_timeout` in `prompt_optimizer.json`, 10–7200,
default 600). The same value applies to the `✦` button and to "Optimize when
workflow runs", so the run-time path no longer has a shorter limit of its own.
It is the time the server may go without sending anything — the connect and
each read are timed separately — not a cap on the whole exchange. A request
that does hit it now fails with a message that names the setting. The unload
button keeps its own short limit; it is a management call, not a generation.

**The browser had a second, shorter limit.** ComfyUI frontend 1.55 and later
give `api.fetchApi` a 60 s timeout of its own and abort the request with a
`Fetch timeout` error — which is what a 600 s setting still ran into after one
minute, while the server went on optimizing and logged `finished` later. The
`✦` and `⏏` calls now opt out of that limit (`timeoutMs: null`), so the server's
`http_timeout` is the only one. An older frontend ignores the option.

### Scope

`nodes.py` (`http_timeout`, `_optimizer_http_timeout`), the settings modal and
`PROMPT_OPTIMIZER_LONG_CALL` in `web/minimax_h3_easy_f_ui.js`. **Restart ComfyUI
and hard refresh.** This supersedes the fixed
`PROMPT_OPTIMIZER_ON_RUN_TIMEOUT_SECONDS` upstream uses.

---

## Reference images LM Studio will not decode

LM Studio's OpenAI-compatible server answers

```
400 'url' field must be a base64 encoded image
```

to a reference it will not decode. The message is misleading: the images this
pack sends *are* base64 data URLs. What the server means is the image format —
it decodes JPEG and PNG and says this for WebP
([lmstudio-bug-tracker #1752](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1752)),
and ComfyUI inputs are often WebP.

With `openai` or `responses` as the API format, a `400` whose body matches that
message now makes the optimizer transcode every attached image to JPEG (quality
90, transparency flattened onto white) and send the request once more. The
thinking-switch retry sequence resumes from the step that failed, since the
switch was not what was rejected. Images that were already JPEG are not resent;
if nothing could be re-encoded, or the server rejects the JPEGs too, the error
is raised with that explanation appended. Sampled video frames are JPEG already
and never trigger this.

### Scope

`nodes.py` (`_OPTIMIZER_IMAGE_REJECTED_RE`, `_optimizer_jpeg_data_url`,
`_optimizer_payload_with_jpeg_images`, the loop in `_optimizer_http_post`).
**Restart ComfyUI.** Gemini takes the file whole with its own mime type and the
local formats decode the parts themselves, so neither is affected.

---

## Frontend file name and prompt editor globals

This fork's frontend is `web/minimax_h3_easy_f_ui.js`. Upstream calls it
`minimax_h3_easy_ui.js`; the two are the same file and `WEB_DIRECTORY = "./web"`
serves every `.js` in the directory, so nothing references the name from Python.
The rename and the flag renames below both exist for the same reason, described
at the end of this section.

### Undo shield globals

The prompt editor's undo shield installs two process-wide guards: a `window`
keydown capture listener (`ensurePromptUndoRedoShield`) and a wrapper around
`LGraphCanvas.prototype.processKey` (`patchLiteGraphPromptProcessKey`). Both are
installed once per page and guarded by flags on `globalThis`.

Those flags were named `__H3_PROMPT_UNDO_SHIELD_INSTALLED`,
`__H3_PROMPT_UNDO_VERSION` and `__H3_PROMPT_PROCESS_KEY_PATCHED` — generic
enough that another extension shipping a derivative of this editor sets the same
flags. `ComfyUI-MiniMax-H3-Studio`'s `web/h3studio_ui.js` does exactly that: it
is this file with its identifiers renamed `h3` → `h3s`, and these three globals
were missed in that rename.

The effect is decided by whichever pack builds a prompt editor first, because
the shield is installed lazily when the editor is created. The pack that loses
the race never installs its shield, and the winner's shield only recognises its
own editor class (`.h3-prompt-editor` here, `.h3s-prompt-editor` there), so it
delegates to LiteGraph. `Ctrl+Z` typed inside the losing pack's prompt editor
then undoes the *graph* instead of the text.

The three flags are therefore now `__MINIMAX_H3_EASY_PROMPT_UNDO_SHIELD_INSTALLED`,
`__MINIMAX_H3_EASY_PROMPT_UNDO_VERSION` and
`__MINIMAX_H3_EASY_PROMPT_PROCESS_KEY_PATCHED`. Both shields then install and
each one handles its own editor. Nothing else about the undo behaviour changes,
and the flags are read nowhere else — they exist only to make the two
installations idempotent.

This is defensive naming, not an endorsement of coexistence. The two extensions
still double-wrap `app.graphToPrompt`, `canvas.drawConnections`,
`canvas.processMouseDown` and `canvas.linkConnector.events.dispatch`, and each
keeps its own one-second editor-theme interval. Those wrappers are scoped to
their own node types, so they cost work rather than correctness.

### Why the file is named differently

`ComfyUI-MiniMax-H3-Studio` ships a `prestartup_script.py` that walks the whole
`custom_nodes/` tree and renames any file called `minimax_h3_easy_ui.js` to
`minimax_h3_easy_ui.js.h3studio-disabled`. It runs on every ComfyUI start, before
any node is registered, and it looks at nothing but the file name — the graph,
the installed nodes and whether either pack is used play no part. The Python
nodes keep loading, so the node still appears with its whole frontend gone.

Matching that name is what triggers it, so this fork does not use it. Two other
ways out, if the file ever has to be called `minimax_h3_easy_ui.js` again:
setting `H3STUDIO_QUARANTINE_LEGACY_EASY_UI=0` in ComfyUI's environment turns
the quarantine off entirely, and a file already renamed can be restored by
dropping the `.h3studio-disabled` suffix.

An installation that ran an older revision of this fork may still hold a stale
`web/minimax_h3_easy_ui.js.h3studio-disabled`. It is not served and can be
deleted.

### Scope

`web/minimax_h3_easy_f_ui.js` only, and it supersedes no upstream section. **Hard
refresh the browser.**

---

## Padding images that do not match the video's aspect ratio

An image whose aspect ratio differs from the selected video size loses part of
itself on the way into the video:

- in **image mode**, a first or last frame is scaled to cover the canvas and
  center-cropped;
- in **reference mode** the node itself does not crop — the reference keeps its
  own shape — but H3 then re-frames it to fill the video, which looks the same
  from the outside.

Three rows under **Advanced options** now let each connected image be padded
out to the video's aspect ratio instead, so the whole picture is what the model
is given:

| Row | What it does |
| --- | --- |
| **Fit: image** | Picks which connected image the two rows below edit. The list names the images the way the `@` picker does (`Image1 · file.png`, …) |
| **Image fit** | *No padding* (default, the behaviour above), *Fit whole image (black bars)*, or *Fit whole image (blurred edges)* — the image's own border pixels stretched outward and blurred |
| **Padded position** | Shown while the selected image is padded: top left, top center, top right, center left, center (default), center right, bottom left, bottom center, bottom right. It decides where the image sits and therefore which sides receive the padding |

Every image keeps its own setting. Select another image in **Fit: image** and
the two rows below switch to that image's values.

What the padding does in each mode:

- **Image mode**: the keyframe is scaled to fit inside the canvas and the rest
  of the frame is filled. The setting belongs to the image, so it follows it
  when **First/last frame setup** swaps which image is the first frame.
- **Reference mode**: the image is padded to the video's aspect ratio first and
  then sized by **Reference size** as before (uniform scale, 32 px grid). With
  *Original (no scaling)* the padded picture is kept at the image's own pixel
  size, give or take the grid alignment.

Things to know:

- **There is no transparent padding.** Both a keyframe and a reference go
  through a 3-channel VAE as a whole picture; nothing in them can say "no
  content here". Black is the closest thing, and the model treats the bars as
  part of the image — a padded first frame usually gives a letterboxed shot,
  and a padded reference may carry its bars into the result unless the prompt
  says otherwise.
- In reference mode this is a hint, not a guarantee: H3 composes the video from
  its references, and may still re-frame a padded one.
- The image itself stays sharp: only the padding is blurred, and the blur
  radius follows the width of the padded band.
- Reference **videos** and audio are not affected; only images are listed.
- The settings are stored with the node, keyed by the node and output an image
  comes from. They therefore survive reordering the links, and are dropped for
  an image that is replaced by one from a different node. Workflows using the
  **Media Bridge** are covered the same way.
- **MiniMax H3 Easy Second Pass Conditioning** rebuilds each keyframe with the
  fit and position its image had, so both passes are framed alike.
- API / headless use: the three rows are editor state and are not sent. The
  server reads hidden `media_fit_N` (`pad` or `pad_blur`) and `media_align_N`
  (`top_left`, `top`, `top_right`, `left`, `center`, `right`, `bottom_left`,
  `bottom`, `bottom_right`) inputs, numbered like `media_N` — or, with a Media
  Bridge, by the position of the image among the connected bridge inputs
  (images, then videos, then audio).
- The new inputs are optional and the last widgets of the node, so workflows
  and API prompts saved before them load and run as before.

This supersedes upstream's statement that a first/last-frame image whose aspect
ratio differs from the video size "uses a centered crop": that is now the
default, not the only option.

### Scope

`nodes.py` and `web/minimax_h3_easy_f_ui.js`. **Restart ComfyUI and hard refresh.**
