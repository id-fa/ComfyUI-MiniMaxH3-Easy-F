# Fork changes

This is a fork of [`ComfyUI-MiniMaxH3-Easy`](https://github.com/nkxx188/ComfyUI-MiniMaxH3-Easy).

[`README.md`](README.md) and [`README_CN.md`](README_CN.md) are kept identical to
upstream. Everything this fork adds or changes is documented here.

This branch is the fork rebuilt on **upstream 1.4.1**, with the fork's features
ported onto it. The earlier line of the fork (`1.0.13-modN`, branch `feature`)
has none of upstream's features since 1.0.13; workflows saved with it are **not**
compatible with this branch in general, with one exception: the prompts in its
tabs are carried over (see *Prompt tabs*). One feature of that line was dropped
on purpose: the `optimizer_clip` node input (see *Prompt optimization with a
ComfyUI text encoder*); a workflow that still has that socket loses it on load.

Fork code lives in its own files (`optimizer_guard.py`, `optimizer_backends.py`,
`conditioning_extras.py`, `media_trim.py`, `text_encoder_device.py`, `segment_encode.py`, `audio_clean.py`, `nodes_fork.py`, `web/minimax_h3_easy_f_*.js`) and is hooked into upstream's files through
short calls marked `Fork:`, so that later upstream releases can be merged.

The pack is named **H3-Easy-F** (project name `h3-easy-f`), and its nodes are in
the **H3-Easy-F** category of the node menu instead of upstream's
`MiniMax H3 Easy` (and, for the built-in 3D Latent Upscale node,
`video/MinimaxH3`). Node names and class ids are upstream's, so workflows are
unaffected.

**Node titles are yours to rename.** Upstream sets every node's title to its
localized default each time a workflow is loaded, so a renamed node went back to
its default name when the workflow was reopened. This fork leaves titles alone:
a renamed node keeps its name, and a new node is titled with its (English) node
name in every browser language. Widget and socket labels are still localized.
(`localizeNodeInstance` in `web/minimax_h3_easy_ui.js`,
`web/minimax_h3_easy_f_media.js`; hard refresh.)

---

## Segment Decode without an FFmpeg executable

Upstream's **Segment Decode** pipes the decoded frames to an `ffmpeg`
executable (the one `imageio-ffmpeg` ships, or one on `PATH`) and runs it a
second time to add the audio; its README lists FFmpeg as a requirement. This
fork encodes and muxes inside the ComfyUI process with **PyAV**, which ComfyUI
itself requires. No executable is looked up and no process is started, so
`imageio-ffmpeg`, an `ffmpeg` on `PATH` and `VHS_FORCE_FFMPEG_PATH` no longer
matter to this node.

The result is the same kind of file: H.264 (`libx264`, preset `veryfast`,
CRF 18, `yuv420p`), AAC audio, fast-start MP4, still written one segment at a
time. An encoding failure is now reported as the exception itself rather than
as FFmpeg's error output.

### Scope

`segment_encode.py`, called from `MiniMaxH3EasySegmentDecode._decode_streaming`
in `nodes.py`. **Restart ComfyUI.**

---

## Latent upscaler checkpoints are read as tensors only

Upstream's **3D Latent Upscale** reads a checkpoint that is not `.safetensors`
(`.pt`, `.pth`, `.ckpt`) with a full unpickle, which runs any code the file
carries. Only the state-dict is ever used, so this fork reads such a file with
`weights_only=True`: tensors and plain containers load as before, and a file
that needs anything else is refused by PyTorch with an error instead of being
executed. `.safetensors` checkpoints are unaffected.

### Scope

`_load_state_dict` in `h3_latent_upscaler.py`. **Restart ComfyUI.**

---

## Text encoder device

Upstream's **Loader** and **Image Loader** load the text encoder wherever
ComfyUI decides: on the GPU when the VRAM state allows it, otherwise on the CPU.
Both nodes now have a **text_encoder_device** option:

| Value | Effect |
|---|---|
| `default` | ComfyUI decides, as upstream does. |
| `cpu` | The encoder is loaded into system RAM and runs there (the same as `device: cpu` on ComfyUI's own Load CLIP). Encoding the prompt is slower, but the encoder never takes VRAM from the video model. |
| `gpu` | The encoder runs on the GPU even when ComfyUI would have picked the CPU (`--lowvram`, a GPU without fp16). ComfyUI still moves it out of VRAM between uses. |

It applies to `.safetensors` and GGUF encoders alike. Workflows saved before the
option existed load with `default`. A **Model Adapter** takes an already loaded
CLIP, so the device is chosen on the node that loaded it. The text encoder the
prompt optimizer uses (the `clip` format) is not affected.

### Scope

`text_encoder_device.py`, called from `_load_text_encoder` in `nodes.py`; the
optional input on `MiniMaxH3EasyLoader` (`nodes.py`) and
`MiniMaxH3EasyImageLoader` (`image_nodes.py`); its label in
`web/minimax_h3_easy_f_labels.js`. **Restart ComfyUI and hard refresh.**

---

## LoRA on the model bundle

Upstream applies LoRAs after the main node: its `Model` output goes through
ComfyUI's Load LoRA nodes on the way to the sampler. That still works.

A new node, **MiniMax H3 Easy LoRA**, does it on the bundle instead: `h3_bundle`
in, `h3_bundle` out, with a **LoRA** file (from `models/loras`) and a
**Strength**. Put it between the **Loader** (or **Model Adapter**) and the main
node, and chain several for several LoRAs.

- The LoRA is applied to the transformer the workflow ends up using, FL2VA or
  REF2VA, when the main node asks for it. Everything fed from that bundle gets
  the patched model, with no LoRA node to repeat on each `Model` wire.
- Model only, like Load LoRA (Model Only): the text encoder is not patched.
- Strength `0` passes the bundle through untouched.
- Changing the LoRA or its strength re-runs this node only. The Loader's text
  encoder, VAEs and transformer stay loaded.
- It is for the video bundle; the H3 Image bundle is a different type and has no
  such node.

### Scope

`nodes_fork.py` (`MiniMaxH3EasyBundleLora`, `_LoraBundle`); its labels in
`web/minimax_h3_easy_f_labels.js`. **Restart ComfyUI and hard refresh.**

---

## Voice Clean: separation, de-reverb, de-noise

Upstream has nothing for cleaning up an audio reference. A new node,
**MiniMax H3 Easy Voice Clean**, takes an `AUDIO` and returns it cleaned, in up
to three steps that always run in this order:

| Step | Widget | What it does |
|---|---|---|
| 1 | **Separation model** | Keeps the voice, removes music and other sounds. |
| 2 | **Dereverb model** | Removes room reverb and echo. |
| 3 | **Denoise model** | Removes hiss and background noise. |

A step whose model is `none` is skipped, and with all three on `none` the audio
passes through untouched. The outputs are **audio** (the cleaned voice) and
**removed** (the input minus the cleaned voice), both with the input's sample
rate, channel count and length. Put the node between whatever loads the audio
and the Media Bridge or the node that uses it.

### Models

All three steps use **Mel-Band Roformer** checkpoints (`.safetensors`, `.ckpt`,
`.pt`, `.pth`). Put them in `models/audio_separation` (create the folder; an
`audio_separation` entry in `extra_model_paths.yaml` works too). Files in
`models/diffusion_models` whose name contains `roformer` are listed as well,
because other Mel-Band Roformer nodes keep theirs there.

The four models below are always offered, on disk or not, **each only in the
list of its own step**: the dereverb models are not in the denoise list, and so
on, so one cannot be picked for the wrong step. **Choosing one that is not on
disk fetches it** into `models/audio_separation` when the
workflow runs (0.4 to 0.9 GB each, with the node's progress bar; Cancel stops
it). The addresses are fixed in the code, and a file is kept only when its size
and SHA-256 are the expected ones, so an interrupted or altered transfer leaves
nothing behind. Nothing is fetched for a model you did not choose, and a file
you put there yourself under the same name is used as it is.

| Step | File | From |
|---|---|---|
| Separation | `MelBandRoformer_fp16.safetensors` | Hugging Face `Kijai/MelBandRoFormer_comfy` (Kim's vocals model; `MelBandRoformer.ckpt` from `KimberleyJSN/melbandroformer` is the same weights) |
| Dereverb | `dereverb_mel_band_roformer_mono_anvuew_sdr_20.4029.ckpt` | Hugging Face `anvuew/dereverb_mel_band_roformer` |
| Dereverb + echo | `dereverb_echo_mbr_v2_sdr_dry_13.4843.ckpt` | Hugging Face `Sucial/Dereverb-Echo_Mel_Band_Roformer` |
| Denoise | `denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt` | Release `v.1.0.7` of `ZFTurbo/Music-Source-Separation-Training` on GitHub |

Other Mel-Band Roformer checkpoints (anvuew's stereo
`..._anvuew_sdr_19.1729.ckpt`, aufr33's `..._aggr_sdr_27.9768.ckpt`, ...) work
when you put the file in the folder yourself.

For any other file the widgets cannot check what it is for (nothing in a
checkpoint says what it was trained to remove), so it is listed in all three
and the widget you pick it in only fixes the order. The model's width, depth,
stem count and mono / stereo are read from the weights, so the `.yaml` that
comes with a checkpoint is not needed. A file that is not a Mel-Band Roformer,
or one trained with another STFT setup than 44.1 kHz / 2048, is refused with an
error instead of producing noise. Checkpoints are read with ComfyUI's safe
loader.

**A mono recording and the stereo dereverb models.** A mono input is given to a
stereo model as the same signal on both channels. The `Sucial` v2 model left
such a signal unchanged in testing (it seems to tell reverb by its stereo
width), while anvuew's `mono` model did remove reverb from it. For a mono
voice, use that one.

### Settings and cost

- **Overlap** (2 to 8, default 4): the audio is processed in eight-second
  chunks that overlap and are cross-faded. Higher is smoother across chunk
  borders and proportionally slower. A clip of eight seconds or less is one
  chunk whatever the value.
- One model is in VRAM at a time, about 1.8 GB at its peak for the usual
  384-wide models (half precision on a CUDA GPU), and ComfyUI is asked to make
  room for it first. A nine-second clip took about 0.7 s per step on an
  RTX 3080 Ti; on the CPU a step takes tens of seconds.
- Audio at another sample rate is resampled to 44.1 kHz for the models and
  back afterwards.

### Scope

`audio_clean.py` (the network, written without `einops`, `librosa` or
`rotary-embedding-torch`, so the pack gains no dependency; after the MIT
licensed `lucidrains/BS-RoFormer` and
`ZFTurbo/Music-Source-Separation-Training`), `nodes_fork.py`
(`MiniMaxH3EasyVoiceClean`); its labels in `web/minimax_h3_easy_f_labels.js`.
**Restart ComfyUI and hard refresh.**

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

A request to an API backend (`openai`, `responses`, `gemini`) is only sent to a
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
  names the file. Only the API formats are checked at save time, so a stale URL
  left under `gguf` blocks nothing.
- Every outbound request goes through one function that checks the destination
  again right before sending, so a check cannot be skipped by a new caller. That
  includes the unload requests to LM Studio and Ollama.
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

---

## Prompt optimization with a GGUF model

**Prompt optimization settings → API format** gains a local choice:

> **GGUF (local llama-cpp)**

It rewrites the prompt with a GGUF model loaded through
[llama-cpp-python](https://github.com/abetlen/llama-cpp-python), so no API URL,
API key or network access is involved. It replaces upstream's HTTP call at the
one place every optimization goes through, so it works wherever upstream
optimizes: the **✦** button, **Optimize when workflow runs**, Context Segments
(whole sequence and per segment) and H3 Image.

`llama-cpp-python` is **not** installed by this node. If it is missing, the
optimizer says so instead of failing obscurely.

### Models

Any `.gguf` under **`models/text_encoders`** or **`models/LLM`** is offered,
including subfolders and any extra roots `extra_model_paths.yaml` maps to those
keys. Files with `mmproj` in the name are listed as vision projectors instead.

### Settings

Selecting this format replaces the API rows with:

- **GGUF model** — the file to load.
- **Vision projector (mmproj)** — `Auto` picks the first `*mmproj*.gguf` next to
  the model; `None` disables vision; or name a file. Only used when **Read
  connected media** is on.
- **Context length** — `n_ctx`, default `16384`. The Prompt Guide bundle alone
  is roughly 18–45 KB, so a small context truncates it.
- **GPU layers** — `n_gpu_layers`, default `-1` (all layers on the GPU).
- **Max generated tokens** — default `4096`. This is the answer length for the
  local model; upstream's own output budgets apply to the API formats only.
  Raise it for long Context Segments prompts.
- **Unload the model after use** — frees it as soon as the prompt comes back
  instead of keeping it for the next click. A **stopped** run unloads the model
  regardless.
- **Describe media one at a time** — only shown while **Read connected media**
  is on. Each attached image gets its own short vision pass, and the prompt is
  then written from those descriptions as text. A guide-sized multimodal request
  is one long uninterruptible prompt evaluation; this splits it into small ones.
  If every description comes back empty, the images are attached to the prompt
  request after all rather than writing a prompt about nothing.

The model stays loaded between optimizations and is released when any of these
settings change, or on demand with the **⏏** button.

### Reasoning models

The optimizer's answer becomes the H3 prompt verbatim, so thinking is always
switched off — there is no toggle. For a turn without media the switch is set
**inside the model's own chat template** (`enable_thinking = false`,
`reasoning_effort = low` prepended to the GGUF's `tokenizer.chat_template`),
which works on every llama-cpp-python build, including 0.4.x where
`create_chat_completion` has no `chat_template_kwargs` at all. A turn with media
goes through a vision chat handler chosen from the filename and constructed with
whichever switch its class declares. `qwen3.5` and later — and names containing
`bonsai`, which are ternary quantizations of Qwen3.6 / 3.8 — pick the Qwen3.5
handler, not the Qwen3-VL one, whose template has no switch to turn.

Whatever reasoning still comes back is removed: a `<think>` block, a block whose
opening tag the template pre-opened (only the closing tag is in the answer), and
Gemma's / Harmony's channel markers. A block that never closes means the model
ran out of tokens while thinking; that is reported as such ("raise the answer
length") instead of as an empty prompt.

**Muse Glimmer 1.5** (Meta; recognised by `muse-glimmer` / `muse-spark` in the
file name) cannot stop reasoning at all — it has a depth, not a switch — so it
runs at the shallowest `reasoning_effort = low`, and its thought is addressed
rather than tagged: everything up to the last `to=user<|message|>` is removed.
No `/no_think` is prepended and no stop string is added for it. Images go through
`GenericMTMDChatHandler`, which renders the GGUF's own template; loading the
projector needs llama-cpp-python 0.4.11 or later (JamePeng's build), and an older
one fails with an error that says so.

### Limits

- Reference **audio** is not shown to a GGUF model: upstream sends it to Gemini
  only, and a chat request has no part for it. Videos arrive as sampled stills
  (see *Reference videos for chat APIs and local models*).
- llama-cpp is not re-entrant, so per-segment optimization runs its segments one
  after another whatever the concurrency setting says.
- **Optimize when workflow runs** loads the GGUF while the H3 models are in
  memory. Use **Unload the model after use** on a card that cannot hold both.

### Scope

`optimizer_backends.py` (`generate_local` and the `_optimizer_gguf_*`
functions), reached from `_optimizer_http_json` in `nodes.py`; the dialog rows
in `web/minimax_h3_easy_f_optimizer.js`. **Restart ComfyUI and hard refresh.**

---

## Prompt optimization with a ComfyUI text encoder

**Prompt optimization settings → API format** gains a second local choice:

> **Text encoder (local)**

It uses a text encoder in ComfyUI's own `.safetensors` format as the LLM, through
the same `tokenize` → `generate` → `decode` calls as ComfyUI's built-in Generate
Text node. No API and no extra Python package is involved. Like the GGUF format
it works wherever upstream optimizes.

### Models

**Text encoder** lists every `.safetensors` / `.sft` under two model
categories, including the folders `extra_model_paths.yaml` maps to them:

- `text_encoders` — ComfyUI's own category. A yaml key of `clip` is its older
  name and lands in the same list.
- `prompt_expansion` — where some installs (StabilityMatrix among them) keep
  LLM-style encoders.

It has to be an LLM-based encoder (Qwen3-VL, Qwen3.5, Gemma). A CLIP or T5 is
refused when it is loaded, with a message that says so. The file is loaded
without a `clip_type`: a type selects an image model's conditioning variant of
the encoder, and the untyped wrapper is the one built to generate. That also
means it is loaded separately from the encoder a workflow uses for H3, even when
both are the same file.

### Settings

- **Text encoder** — the file to load.
- **Max generated tokens** — shared with the GGUF format.
- **Unload the model after use** — frees the encoder as soon as the prompt comes
  back. A stopped run frees it regardless. **⏏** frees it on demand.

### Connected media

With **Read connected media** on, each attached image - and each video, as its
sampled stills - is described by the encoder in a pass of its own, and the
prompt is then written from those descriptions as text. A text encoder has a single slot per modality, so sending
a whole reference set at once is lossy; one image per pass avoids that. Images
are shrunk to 1 MP first. Audio is not shown to it.

If the encoder cannot read an asset - a text-only file without its vision
tower, for one - the prompt is still written, but the model is told that media
was attached and went unread, so it does not write as if there had been none.

comfy's `generate` is considerably slower than llama-cpp on comparable weights
and reports no progress. The log now states the speed of each pass
(`generated N tokens in S s`), and the run is bounded by **Max generated
tokens**. For routine use the GGUF format is the faster one.

### Notes

- From the editor the run is **refused while a workflow is executing**: ComfyUI's
  model management has no lock, and loading a model next to the executor races
  over the same VRAM bookkeeping. During **Optimize when workflow runs** the
  caller is the executor itself, so there is nothing to refuse.
- Stopping from the editor goes through ComfyUI's interrupt flag, which the
  encoder's next operation checks. A stale flag left by a Cancel pressed with
  nothing running is cleared before the run starts.

The older line of this fork also took an encoder wired to an `optimizer_clip`
input on the node. That input was **not carried over**: the file setting covers
the editor and the workflow run alike, and the wired variant needed its own path
through the node.

### Scope

`optimizer_backends.py` (`_optimizer_clip_*`, `OPTIMIZER_CLIP_CATEGORIES`, the
`clip_models` route); `web/minimax_h3_easy_f_optimizer.js`. **Restart ComfyUI
and hard refresh.**

---

## Reference videos for chat APIs and local models

Upstream shows a reference video to **Gemini** only; for every other format it is
read from disk and then left out, because a chat request has no video part. With
**Read connected media** on, a video now reaches **OpenAI-compatible**, **OpenAI
Responses**, **GGUF** and **Text encoder** as sampled stills. Gemini still gets
the file whole.

- **Which frames.** One candidate per second is decoded (seeking, then decoding
  forward to the target, since a seek only reaches the keyframe before it). The
  **first and last** candidates are always kept, and the rest of the budget goes
  to the candidates that changed most from the one before. Even spacing would
  spend the whole budget on a held shot and miss the cut in the middle.
- **How many.** **Video reference frames** in the settings, 2–12, default 4.
- **Telling the model what it got.** The stills are preceded by a text part:
  *"[Reference video <Video 1>] The next 4 images are frames sampled from this
  one video at 0.0s / 5.0s / 7.0s / 8.0s of a 8.0s clip. The spacing is uneven,
  so read the timestamps…"*. Without it several frames of one clip are
  indistinguishable from several unrelated images, and uneven timestamps read
  as equal steps turn a held shot and a cut into a slow continuous move.
- **Local models.** With **Describe media one at a time** (GGUF) or the text
  encoder format, the note and its stills are one asset and get one describe
  pass, labelled with the video's tag.

The "media parts attached" number in upstream's system prompt counts parts, so
one video adds its stills plus the note to it.

Audio references are still only sent to Gemini.

### Scope

`optimizer_backends.py` (`video_still_parts`, `_optimizer_video_still_parts`,
`_select_change_frames`, `_attached_media_items`), called from
`_optimizer_media_parts` in `nodes.py`. Needs PyAV, which ComfyUI ships.

---

## API formats: reasoning, retries, timeout

The request upstream sends to an API is now made by the fork
(`optimizer_backends.http_call`), with the same payload and four differences:

- **Reasoning is switched off.** OpenAI-compatible requests carry
  `chat_template_kwargs.enable_thinking=false` and `reasoning_effort=low`
  (llama.cpp server, vLLM, SGLang, LM Studio and Ollama read these); Gemini gets
  `thinkingConfig.thinkingBudget=0`; the Responses API gets nothing, because it
  rejects the chat field and keeps reasoning in separate output items anyway. An
  endpoint that rejects the extra fields (400 / 404 / 422) is asked again
  without them. The answer then goes through the same cleanup as the GGUF
  format, on top of upstream's own.
- **A rejected image format is retried as JPEG.** LM Studio answers
  `'url' field must be a base64 encoded image` to a WebP reference — it is the
  format it will not decode, not the encoding. The images are transcoded once
  and the request repeated.
- **One timeout, and it is a setting.** **Request timeout (seconds)**, 10–7200,
  default 1200, applies to the **✦** button and to optimizing on run alike
  (upstream uses two fixed values). A timeout is reported with a message that
  names the setting.
- **Redirects and destinations** are checked as described above.

### Scope

`optimizer_backends.py` (`http_call`, `_optimizer_http_post`,
`_optimizer_thinking_off_payload`, `_strip_optimizer_output`).

---

## Optimizer settings is a button, and a wider dialog

Upstream opens the settings dialog with a boolean switch under **Advanced
options** that flips back to `false` by itself. The frontend replaces that row
with a button of the same name, on all four nodes that have it. The
`prompt_optimizer_settings` input still exists on the server and is still
always sent as `false`, so saved workflows and API prompts are unaffected.

This supersedes upstream's "set **Optimizer settings** to `true`" instruction:
click the button instead.

The dialog itself is 560 px wide instead of 440, and a long model file name in
one of its lists no longer widens every row past the dialog (which showed as a
horizontal scrollbar with the GGUF format); long names wrap in the list.

### Scope

`web/minimax_h3_easy_f_optimizer.js` (`installPromptOptimizerSettingsButton`,
`ensureForkStyles`), called from `bindPromptOptimizerWidgetCallbacks` in
`web/minimax_h3_easy_ui.js`. **Hard refresh.**

---

## Unloading the model

The prompt editor's toolbar carries an **⏏** button next to **✦**. It hands back
whatever VRAM the configured optimizer backend is holding:

- **GGUF / Text encoder** — frees the model this process loaded. Refused with a
  message while an optimization is running: closing a model llama-cpp is still
  generating with takes the process down.
- **OpenAI-compatible / OpenAI Responses** — asks the server to drop the
  configured model. Which request that is, is worked out from the server itself:
  LM Studio answers `/api/v1/models`, Ollama answers `/api/ps`, and neither has
  the other's route. LM Studio is then told `/api/v1/models/unload`, Ollama is
  asked for a generation with `keep_alive: 0`. A plain OpenAI-compatible server
  or a cloud endpoint has nothing of the kind and says so.
- **Gemini native** — the button is hidden; there is nothing to free.

**Unload the model after optimizing (LM Studio / Ollama)** in the settings does
the same thing automatically after every optimization, from the button and from
a workflow run alike. It is off by default and can never fail an optimization:
the prompt is already in hand when it runs.

**This replaces upstream's `Ollama` API format**, which differs from
OpenAI-compatible only by that unload call and covers Ollama alone. Ollama is
used through **OpenAI-compatible**, and the one switch also frees LM Studio. A
`prompt_optimizer.json` that says `"api_format": "ollama"` is read as `openai`
with the switch on (or off, if `unload_ollama_after_optimize` was off).

### Scope

`optimizer_backends.py` (`_optimizer_remote_unload`, `canonical_format`,
`fork_settings`, the `prompt_optimizer_unload` route);
`web/minimax_h3_easy_f_optimizer.js`.

---

## Stopping a running optimization

Upstream's stop button in the status strip only aborts the browser's request.
It now also tells the server (`POST /minimax_h3_easy/prompt_optimize_cancel`
with the run's id):

- **Text encoder** — stopped through ComfyUI's interrupt, and the encoder is
  unloaded.
- **GGUF** — generation stops between tokens and the model is unloaded, so the
  VRAM comes back. Loading the model and evaluating the prompt cannot be
  interrupted; a stop pressed then takes effect at the first token.
- **API formats** — a request in flight cannot be interrupted and may still be
  billed; its answer is discarded.

Per-segment optimization sends its segments under one id, so one stop ends all
of them, including those still waiting for the model. During a workflow run
there is no id and ComfyUI's own Cancel applies.

### Scope

`optimizer_backends.py` (`cancellable`, the cancel registry);
`cancelPromptOptimization` in `web/minimax_h3_easy_ui.js`.

---

## Media Bridge references, and the Media Switch

### `@` mentions through a Media Bridge

Upstream resolves `@` mentions, and the list of media the optimizer is shown,
for media wired straight into the node and for a **Media Loader**. A node fed by
a **Media Bridge** has none of those links, so the mention menu is empty there,
existing mentions go out unresolved, and the optimizer is told nothing is
connected.

The media a bridge packs is now treated like any other: the mention menu lists
it, mentions resolve to the right `<Picture N>` / `<Video N>` / `<Audio N>`, and
**Read connected media** sends it. The numbering follows the order the bridge
packs in - images, then videos, then audio, each bounded by its count widget,
unconnected slots skipped - and a source that is muted or bypassed drops out and
shifts the rest down, exactly as it does on the server.

### Media Switch

A new node, **MiniMax H3 Easy Media Switch**, with five `media_bundle_N` inputs
and one `media_bundle` output. It passes on the **first input whose bundle holds
any media**; an input that is unconnected, muted, bypassed, or an active bridge
or loader with nothing in it is skipped. With nothing to pass on it outputs an
empty bundle, which the node treats as "no media".

It is for keeping several reference sets wired at once - Media Bridges, Media
Loaders, or a mix - and choosing between them by bypassing their groups instead
of rewiring. Mentions and the optimizer follow whichever set the switch picks,
and the mention chips refresh when a bypass changes that choice.

Its inputs accept any type on purpose: ComfyUI resolves a bypassed bridge by
passing one of the bridge's own inputs through, and a typed input would fail
validation for the whole prompt where the switch can simply ignore what is not a
bundle.

### Media Loader filenames as widgets

Upstream's **Media Loader** keeps its whole library in one JSON widget,
`media_state`, so tools that read other nodes' widgets by name (ComfyUI's
`%Node.widget%` text replacement, PromptPalette-F's Node Value Template) have no
filename to read. The loader now also carries one hidden widget per **enabled**
file: `image_1`, `image_2`, ..., `audio_1`, ..., `video_1`, ... - numbered per
kind in the displayed order, the same numbers the cards show. A disabled file
has no widget and the ones after it move up.

```
%MiniMaxH3EasyMediaLoader.image_1%            ->  portraits/anna_01.png
%MiniMaxH3EasyMediaLoader.image_1|basename%   ->  anna_01     (Node Value Template)
```

The value is the name as the loader stores it, relative to ComfyUI's `input`
folder. The widgets are frontend-only: not saved in the workflow, not sent to
the server, and upstream's `media_state` is untouched.

### Scope

`nodes_fork.py` (`MiniMaxH3EasyMediaSwitch`), registered from `__init__.py`;
`web/minimax_h3_easy_f_media.js` (`effectiveMediaLinks`,
`resolveMediaBundleSource`, `syncMediaLoaderFilenameWidgets`), called from
`mentionOptions`, `promptOptimizerResources`, the `graphToPrompt` patch,
`mediaLoaderWriteState` and `mediaLoaderRender` in
`web/minimax_h3_easy_ui.js`. **Restart ComfyUI and hard refresh.**

---

## Trimming and downscaling a Media Loader video

Upstream's **Media Loader** always loads a video file whole. A long recording
therefore has to be cut in another program first - and until it is, every frame
of it is decoded into memory on each run.

**Double-click a video's thumbnail** in the Media Loader to open the trim editor
and choose the part to use, **15 seconds at most**:

- the preview plays the selection as a loop (click the picture or press
  `Space`); sound is off until the speaker button is pressed;
- on the timeline, drag either **handle** to move that end, the **bar above the
  track** to move the whole window, and anywhere else on the track to scrub.
  A window cannot be stretched past 15 seconds: the other end follows instead,
  so dragging one handle through a long file carries the window along;
- **Start** / **End** take seconds directly, and **Set to playhead** (keys `I`
  and `O`) puts that end where the playhead is;
- the mouse wheel zooms the timeline around the pointer and `Shift`+wheel pans
  it; **Zoom to selection** and **Show all** jump between the two views, and the
  thin strip under the track shows where the view sits in the file;
- `←` / `→` step by 1/30 s (`Shift`: one second), `Esc` cancels.

**Apply** stores the window, **Use the whole video** removes it, **Cancel**
changes nothing. A trimmed video shows `✂` and its trimmed length on the card in
place of the file's duration, and the window's first frame as its thumbnail.

On a run only the window is decoded - ComfyUI seeks to it, so a long file costs
what the window costs - and the audio is cut to the same span. The prompt
optimizer samples its stills from the window too, and counts their timestamps
from the window's start. The exception is the **Gemini** format, which is sent
the file itself and so still sees all of it.

Notes:

- The window is in seconds, not frames. The first frame is the first one at or
  after **Start**, and frames from **End** onwards are left out.
- A video that is not trimmed is loaded whole, as before, however long it is.
  Selecting the whole of a short file is the same as not trimming it.
- A container the browser cannot play (MKV, AVI, ...) has no preview; the editor
  then only offers the two number fields.
- The windows are saved in the workflow, per file, and removed with the file.
  The file on disk is never modified. In an API-format export they are inside
  `media_state`, as `"trim": [start, end]` on the video's entry; the server
  cuts a longer window to 15 seconds from its start.
- Loading part of a file needs a ComfyUI whose `VideoFromFile` accepts
  `start_time` (the one that added the Trim Video node); on an older one a
  trimmed video fails with a message saying so.

### Downscaling

The same editor has a **Downscale** list: *Original size*, or a limit for the
video's **long side** (1920 down to 384 px). Beside it the editor shows what
that does to this file, for example `3840×2160 → 1280×720`.

Upstream's loader decodes every frame at the file's own size, and ComfyUI holds
them all as one float tensor: 15 seconds of 4K at 24 fps is about 36 GB of RAM
before the node that resizes them to the generation size is ever reached. With a
limit set, each frame is scaled down the moment it is decoded, so only one
full-size frame exists at a time.

- The file is not changed and nothing is re-encoded; the limit can be changed
  or removed at any time. It is independent of the trim: **Apply** and **Use
  the whole video** both store what the list shows.
- A video whose long side is already within the limit is left exactly as it is
  (it is never enlarged). The aspect ratio is kept and both sides are rounded to
  even numbers.
- A scaled video shows `≤1280` (its limit) on the card, above the duration.
- The picture's size is known only where the browser can play the file; for
  other containers the list still works, without the preview of the result.
- Scaling is an area average of the decoded frame, applied after the rotation
  the file asks for. The prompt optimizer's stills are sampled from the file as
  before and are not affected.
- In an API-format export it is `"scale": 1280` on the video's entry in
  `media_state`.
- The memory is saved by wrapping a private method of ComfyUI's decoder
  (`VideoFromFile._decode_frames`). On a ComfyUI that does not have it the
  frames are resized after decoding instead - the result is the same, the
  memory is not saved, and the console says so.

### Scope

`media_trim.py` (`edits_from_state`, `video_components`, `normalize_trim`,
`normalize_scale`, `scaled_size`), called
from `MiniMaxH3EasyMediaLoader.load`, `_media_loader_load_video` and
`_optimizer_media_parts` in `nodes.py`; the `window` argument of
`video_still_parts` in `optimizer_backends.py`; `web/minimax_h3_easy_f_trim.js`,
called from the `graphToPrompt` patch, `promptOptimizerResources`,
`mediaLoaderWriteState`, `mediaLoaderCreateCard` and `mediaLoaderSyncGroup` in
`web/minimax_h3_easy_ui.js`. **Restart ComfyUI and hard refresh.**

---

## LoRA trigger words

The main node (**MiniMax H3 Easy**) has an optional socket-only input,
**LoRA trigger words**: a string of comma- or newline-separated words, typically
wired from a LoRA loader that outputs them.

- Words the prompt does not already contain are **prepended** to it, the
  position LoRA captions train on. A word the prompt already spells out (whole
  phrase, case-insensitive) is left where the user put it.
- They go in **after every optimizer pass**, right before the prompt is
  conditioned on. An optimizer that saw them could reword or drop them.
- They are **never written back to the editor**. When "Optimize when workflow
  runs" reports the optimized prompt to the node, it reports it without the
  trigger words: a trigger baked into the saved prompt would outlive the LoRA it
  belonged to.

Only the main node has the input. Context Segments, Selected Video Context and
H3 Image do not.

### Scope

`conditioning_extras.py` (`insert_trigger_words`), called from
`MiniMaxH3Easy.generate` in `nodes.py`.

---

## Aspect ratio from a connection

Upstream's **Aspect ratio** is a list widget only: its value cannot be supplied
by another node (the frontend sends the widget's value even when its socket is
wired, and the server accepts no other type there). The main node
(**MiniMax H3 Easy**) has an optional socket-only input, **Aspect ratio
override**, that accepts **any type**. When it is connected, its value replaces
the widget's; when it is not, nothing changes.

| Connected value | Read as |
|---|---|
| `"16:9"`, `"16:9 (Widescreen)"`, `"1280x720"`, `"1080/1920"` | width : height |
| a number, or a string holding one (`1.778`, `"0.5625"`) | width ÷ height |
| a `(width, height)` pair, or a dict with `width` and `height` | width : height |
| IMAGE, MASK, LATENT, VIDEO | its own width : height |

The result is **snapped to the nearest of the widget's eight ratios** - the H3
context and the nodes that read it (Aspect Ratio, second pass) only know those.
So an image of 1000 x 700 selects `3:2`, not a 10:7 canvas. A value that cannot
be read as a ratio stops the run with an error instead of silently falling back.

- An empty string is treated as "not connected".
- With **Resolution** set to *Custom*, width and height decide the canvas and the
  override has no effect on it, as with the widget.
- The widget keeps showing its own value: a connected one is only known when
  the workflow runs.
- The output of this pack's **Aspect Ratio** node can be connected directly.

Only the main node has the input. Context Segments, Selected Video Context and
H3 Image do not.

### Scope

`conditioning_extras.py` (`override_aspect_ratio`), called from
`MiniMaxH3Easy.generate` in `nodes.py`.

---

## Padding images that do not match the video's aspect ratio

By default an image whose shape differs from the video is **cropped** to the
frame when it is a first / last frame, and **re-framed by the model** when it is
a reference image. Either can cut off what the image was chosen for. Each
connected image can instead be padded out to the video's aspect ratio.

The **▣** button in the prompt editor's toolbar opens a small panel listing the
connected images, each with two choices:

- **Fit** - *No padding* (upstream's behaviour), *Fit whole image (black bars)*,
  or *Fit whole image (blurred edges)*, where the border pixels are stretched
  outward and blurred and the image is pasted back sharp on top.
- **Position** - where the image sits in the frame, nine positions from top left
  to bottom right. Only meaningful once there is free space, so it is disabled
  for an unpadded image.

The button is highlighted while any connected image is padded.

Things to know:

- **There is no transparent fill.** First/last frames and references both go
  through a 3-channel VAE with no mask, so the model sees the bars as part of
  the picture. The blurred fill is usually the less intrusive of the two.
- **First / last frames:** the whole image is contained in the frame instead of
  covering it. The setting belongs to the image, so it follows it when
  *First/last frame setup* swaps the frames, and the second-pass conditioning
  node re-frames the image the same way at its own resolution.
- **Reference images:** nothing was cropped here to begin with. A padded
  reference is grown to the video's aspect ratio first and then sized by
  *Reference size* as usual, so the image itself is still scaled uniformly.
- The settings are stored on the node, keyed by the image's source rather than
  its position, so reordering the links keeps each image's setting. They work
  for images wired directly, through a Media Bridge or Media Switch, and from a
  Media Loader.

Only the main node supports it; the button is hidden on Context Segments,
Selected Video Context and H3 Image.

### Scope

`conditioning_extras.py` (`fit_image`, `media_fit_settings`, `keyframe_fits`,
`padded_reference_size`), used by `_empty_image_conditioning`,
`_reference_conditioning` and the second-pass node in `nodes.py`;
`web/minimax_h3_easy_f_fit.js`. **Restart ComfyUI and hard refresh.**

---

## Prompt tabs: Source and Optimized

The main node's prompt editor has a strip of tabs above it and a footer below
it, with a Source / Optimized toggle on the footer's left:

```
[ Tab 1 ] [ ◀ Tab 2 ▶ × ] [ + ]
┌──────────────────────────────────────────────────────────────────────┐
│ the prompt that is shown                                             │
└──────────────────────────────────────────────────────────────────────┘
[ Source | Optimized ● ] [ ⟳ ]                              ✦ ⏏ ▣ </>
```

The tabs have the strip to themselves. When there are more than fit in one row
they wrap onto further rows, so every tab and **+** stay reachable however
narrow the node is. The editor gives up the room for the extra rows; a node
whose editor is already at its smallest grows by the missing height instead
(and keeps it when the rows go away again - the height is yours to set).

Upstream floats its tool buttons and its "optimizing" status over the bottom of
the editor, where a long prompt scrolls underneath them. On the main node that
row is now a footer under the text: the tool buttons are on its right, and the
status appears right of the toggle.

Each **tab** is a prompt of its own, so several ideas live in one node and are
switched with a click. Each tab holds two prompts:

- **Source** - the prompt you write.
- **Optimized** - what the optimizer made of it, editable by hand. A dot marks
  it while it holds something.

**Whichever of the two is shown is the one that is generated from.** There is no
hidden choice: with Source shown the run uses Source, with Optimized shown it
uses Optimized.

### What optimization does to them

- **✦** always optimizes the tab's **Source** prompt and writes the result to
  **Optimized**, switching the editor to it. Pressing ✦ again with Optimized
  open starts from Source again, not from the previous result. Source is never
  overwritten by an optimization.
- **Optimize when workflow runs** (the setting) optimizes the prompt that is
  shown: with Source shown the run optimizes it and the result lands in
  Optimized; with Optimized shown the prompt is used as it stands and is not
  optimized again.
- **⟳ Force optimize on run** (per node, on the strip) makes every run optimize
  again from **Source** and overwrite Optimized, whichever field is shown and
  whatever the setting says. It is the way to get a fresh variation per queue.
  A prompt wired in from another node is never optimized, forced or not.
- Undo does not reach back across an optimization: one history cannot span two
  prompts, and the text it would restore is still in Source.

### Tabs

Click a tab to open it; it reopens on the field it was left on. **+** adds one
(up to 12), **×** deletes the open one (asking first when it holds text), **◀ ▶**
move it, and a **double-click on the name** renames it.

### The tab's name as an output

The node has a third output, **prompt_tab_label**, carrying the open tab's name,
and a hidden widget of the same name for tools that read other nodes' widgets by
name (ComfyUI's `%MiniMaxH3Easy.prompt_tab_label%` text replacement,
PromptPalette-F's Node Value Template) - to put the tab name into a filename,
for one. Renaming a tab re-runs the node, since the name is an input.

### Compared with upstream, and with the older fork line

Upstream has one prompt per node, and an optimization overwrites it; it keeps
the previous text only in memory, until the page is reloaded. Workflows saved by
upstream open as one tab with their prompt as Source.

The older line of this fork (`1.0.13-modN`) showed the two fields stacked and
generated from Optimized whenever it held text. Here they share one editor and
the toggle decides, which is what makes the feature a layer over upstream's
editor instead of a rewrite of it.

Its saved prompts are converted when such a workflow is opened: every tab keeps
its name, its Source and its Optimized text, and the tab that was open stays
open. A tab whose Optimized field held text opens on **Optimized**, the others
on **Source** - the field that line would have generated from, so the workflow
runs the same prompt as before. Its **Force optimize on run** switch becomes
the `⟳` button's state. The rest of such a workflow (padding settings, the
`optimizer_clip` connection) is not converted.

Tabs are on the main node only. Context Segments, Selected Video Context and H3
Image keep upstream's editor.

### Scope

`web/minimax_h3_easy_f_tabs.js`, called from `renderEditorFromNode`,
`setPromptFromOptimizedText`, `optimizePromptFromEditor`, the `graphToPrompt`
patch and `onSerialize` in `web/minimax_h3_easy_ui.js`;
`_optimize_prompt_on_run(force=...)`, `IS_CHANGED` and the third output of
`MiniMaxH3Easy` in `nodes.py`. **Restart ComfyUI and hard refresh.**
