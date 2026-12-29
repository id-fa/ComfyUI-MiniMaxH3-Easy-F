"""Voice clean-up with Mel-Band Roformer checkpoints: separation, de-reverb, de-noise.

The three stages are the same network with different weights, so this module is
one model and one chunked inference loop. It is used by MiniMaxH3EasyVoiceClean
in nodes_fork.py.

The network follows the Mel-Band Roformer of lucidrains/BS-RoFormer as it is in
ZFTurbo/Music-Source-Separation-Training (both MIT licensed), rewritten without
einops, rotary-embedding-torch and librosa so the pack gains no dependency. The
parameter names are kept, because the published checkpoints are loaded by name.

Nothing here imports nodes.py. ComfyUI itself is imported inside the functions
that need it, so the model can be exercised with torch alone.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import threading

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# What every published Mel-Band Roformer checkpoint was trained with. None of it
# is stored in a checkpoint, so it cannot be read back from one: a model trained
# with another STFT is refused by the band check in `_config_from_state_dict`
# (when the bands differ) or sounds wrong (when only the hop does).
SAMPLE_RATE = 44100
STFT_N_FFT = 2048
STFT_HOP = 441
STFT_WIN = 2048

# Eight seconds, the `audio.chunk_size` of all the published configs.
CHUNK_SIZE = 352800

MODEL_EXTENSIONS = (".safetensors", ".ckpt", ".pt", ".pth")
NO_MODEL = "none"

_HF = "https://huggingface.co/{}/resolve/{}/{}"
_MSST_RELEASE = "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v.1.0.7/{}"

# The models the node fetches when one is chosen and is not on disk:
# name -> (url, size in bytes, sha256). The addresses are constants and the
# Hugging Face ones name a commit, so nothing a workflow or a request carries
# decides where the server connects; the hash decides what is kept. The three
# Hugging Face hashes are the ones the site itself reports for the files.
KNOWN_MODELS = {
    "MelBandRoformer_fp16.safetensors": (
        _HF.format("Kijai/MelBandRoFormer_comfy", "7dc5fa7824f1f3089a5c4b130d767004ccc1ed12",
                   "MelBandRoformer_fp16.safetensors"),
        456479072, "6119aef379a6c7264e0b37db65ae1e6488b8ca4a00baf56d6d244737b8488226",
    ),
    "dereverb_mel_band_roformer_mono_anvuew_sdr_20.4029.ckpt": (
        _HF.format("anvuew/dereverb_mel_band_roformer", "cef05ad2b5b3145ea5c149d3ad5d1f8439b34d06",
                   "dereverb_mel_band_roformer_mono_anvuew_sdr_20.4029.ckpt"),
        913097978, "f099ee717eb57fb0ad5eb0e7c9ad6787c36168140b61ce2b158b90c2c4ecee79",
    ),
    "dereverb_echo_mbr_v2_sdr_dry_13.4843.ckpt": (
        _HF.format("Sucial/Dereverb-Echo_Mel_Band_Roformer", "9c83bf27196213e6107cf0de5ff2d06d56a46876",
                   "dereverb_echo_mbr_v2_sdr_dry_13.4843.ckpt"),
        455862568, "396432f5af25992fe82d0286634bd879027c073721db6ab10199e75459708b9f",
    ),
    "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt": (
        _MSST_RELEASE.format("denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt"),
        913097300, "7c1c39191edc34e942ca7f2346ce6b6c0e1208a5f76349ffce6f696bd12910de",
    ),
}

# What each known model is for. The node offers a known model only in the list
# of its own step, on disk or not, so the de-reverb model cannot be picked as
# the de-noise one. A file that is not in this table is offered in all three:
# nothing in a checkpoint says what it was trained to remove.
STEPS = ("separation", "dereverb", "denoise")
KNOWN_MODEL_STEPS = {
    "MelBandRoformer_fp16.safetensors": "separation",
    "dereverb_mel_band_roformer_mono_anvuew_sdr_20.4029.ckpt": "dereverb",
    "dereverb_echo_mbr_v2_sdr_dry_13.4843.ckpt": "dereverb",
    "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt": "denoise",
}


def known_model_step(name: str):
    """The step a known model belongs to, or None for any other file.

    By file name without its folder, so a known model kept in a subfolder is
    still recognized.
    """
    return KNOWN_MODEL_STEPS.get(str(name).replace("\\", "/").rsplit("/", 1)[-1])


_FETCH_LOCK = threading.Lock()


def fetch_known_model(name: str, folder: str) -> str:
    """Put the known model `name` into `folder` and return its path.

    Written to a `.part` file and renamed only when the size and the hash are
    the expected ones, so a stopped or damaged transfer never leaves a file the
    node would then try to load.
    """
    import comfy.model_management as model_management
    import comfy.utils
    import requests

    url, size, sha256 = KNOWN_MODELS[name]
    target = os.path.join(folder, name)
    partial = target + ".part"
    with _FETCH_LOCK:
        if os.path.isfile(target):
            return target
        os.makedirs(folder, exist_ok=True)
        logging.info("MiniMax H3 Easy: fetching %s (%.0f MB) from %s", name, size / 2 ** 20, url)
        progress = comfy.utils.ProgressBar(size)
        digest = hashlib.sha256()
        received = 0
        complete = False
        try:
            with requests.get(url, stream=True, timeout=(15, 60)) as response:
                response.raise_for_status()
                with open(partial, "wb") as handle:
                    for block in response.iter_content(chunk_size=1 << 20):
                        handle.write(block)
                        digest.update(block)
                        received += len(block)
                        progress.update_absolute(min(received, size), size)
                        model_management.throw_exception_if_processing_interrupted()
            if received != size or digest.hexdigest() != sha256:
                raise ValueError("the file received is not the expected one (size or checksum differs)")
            os.replace(partial, target)
            complete = True
        except (requests.RequestException, OSError, ValueError) as error:
            raise RuntimeError(
                f"Could not fetch {name}: {error}. Get it from {url} and put it in {folder}."
            ) from error
        finally:
            if not complete and os.path.exists(partial):
                os.remove(partial)
    return target


# --------------------------------------------------------------------------
# Mel bands
# --------------------------------------------------------------------------

def _mel_filter_bank(sample_rate: int, n_fft: int, n_mels: int) -> np.ndarray:
    """librosa.filters.mel with its defaults (Slaney scale, Slaney norm, float32).

    Only which entries are non-zero matters here: that pattern decides which STFT
    bins belong to which band, and so the shapes of the checkpoint's layers.
    """
    f_sp = 200.0 / 3
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0

    def hz_to_mel(hz):
        hz = np.asanyarray(hz, dtype=np.float64)
        mel = hz / f_sp
        log_region = hz >= min_log_hz
        return np.where(log_region, min_log_mel + np.log(np.maximum(hz, 1e-12) / min_log_hz) / logstep, mel)

    def mel_to_hz(mel):
        mel = np.asanyarray(mel, dtype=np.float64)
        hz = f_sp * mel
        log_region = mel >= min_log_mel
        return np.where(log_region, min_log_hz * np.exp(logstep * (mel - min_log_mel)), hz)

    fft_freqs = np.fft.rfftfreq(n=n_fft, d=1.0 / sample_rate)
    mel_freqs = mel_to_hz(np.linspace(hz_to_mel(0.0), hz_to_mel(sample_rate / 2.0), n_mels + 2))
    fdiff = np.diff(mel_freqs)
    ramps = np.subtract.outer(mel_freqs, fft_freqs)

    weights = np.zeros((n_mels, 1 + n_fft // 2), dtype=np.float32)
    for index in range(n_mels):
        lower = -ramps[index] / fdiff[index]
        upper = ramps[index + 2] / fdiff[index + 1]
        weights[index] = np.maximum(0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_freqs[2:n_mels + 2] - mel_freqs[:n_mels])
    weights *= enorm[:, np.newaxis].astype(np.float32)
    return weights


def _freqs_per_band(num_bands: int) -> torch.Tensor:
    bank = torch.from_numpy(_mel_filter_bank(SAMPLE_RATE, STFT_N_FFT, num_bands))
    # As the reference does: the first bin is in no band by the formula, and the
    # last one is a rounding accident away from zero.
    bank[0, 0] = 1.0
    bank[-1, -1] = 1.0
    return bank > 0


# --------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------

class _Rotary:
    """Rotary position embedding for queries and keys.

    Not a Module: the frequencies are fixed, and the copies of them that the
    checkpoints carry (one per attention layer) are dropped on load.
    """

    def __init__(self, dim: int):
        self.freqs = 1.0 / (10000 ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))
        self._cache = {}

    def _cos_sin(self, length: int, device):
        key = (length, str(device))
        cached = self._cache.get(key)
        if cached is None:
            positions = torch.arange(length, device=device, dtype=torch.float32)
            angles = positions[:, None] * self.freqs.to(device)[None, :]
            angles = angles.repeat_interleave(2, dim=-1)
            cached = (angles.cos(), angles.sin())
            self._cache = {key: cached}
        return cached

    def rotate(self, t: torch.Tensor) -> torch.Tensor:
        cos, sin = self._cos_sin(t.shape[-2], t.device)
        # In float32 and cast back, as the reference does under autocast.
        x = t.float()
        pairs = x.reshape(*x.shape[:-1], -1, 2)
        rotated = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).reshape(x.shape)
        return (x * cos + rotated * sin).to(t.dtype)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.normalize(x, dim=-1) * self.scale * self.gamma


def _feed_forward(dim: int, dim_inner: int) -> nn.Sequential:
    # The Identity entries stand where the reference has Dropout: the indices of
    # the Linear layers are part of the checkpoint's key names.
    return nn.Sequential(
        _RMSNorm(dim), nn.Linear(dim, dim_inner), nn.GELU(), nn.Identity(),
        nn.Linear(dim_inner, dim), nn.Identity(),
    )


class _FeedForward(nn.Module):
    def __init__(self, dim: int, dim_inner: int):
        super().__init__()
        self.net = _feed_forward(dim, dim_inner)

    def forward(self, x):
        return self.net(x)


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, rotary: _Rotary):
        super().__init__()
        self.heads = heads
        self._rotary = rotary
        dim_inner = heads * dim_head
        self.norm = _RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, dim_inner * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(nn.Linear(dim_inner, dim, bias=False), nn.Identity())

    def forward(self, x):
        x = self.norm(x)
        batch, length, _ = x.shape
        q, k, v = self.to_qkv(x).reshape(batch, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q = self._rotary.rotate(q)
        k = self._rotary.rotate(k)
        out = F.scaled_dot_product_attention(q, k, v)
        gates = self.to_gates(x).transpose(1, 2).unsqueeze(-1).sigmoid()
        out = (out * gates).transpose(1, 2).reshape(batch, length, -1)
        return self.to_out(out)


class _Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, ff_inner, rotary, norm_output):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleList([_Attention(dim, heads, dim_head, rotary), _FeedForward(dim, ff_inner)])
            for _ in range(depth)
        ])
        self.norm = _RMSNorm(dim) if norm_output else nn.Identity()

    def forward(self, x):
        for attention, feed_forward in self.layers:
            x = attention(x) + x
            x = feed_forward(x) + x
        return self.norm(x)


class _BandSplit(nn.Module):
    def __init__(self, dim: int, dim_inputs):
        super().__init__()
        self.dim_inputs = tuple(dim_inputs)
        self.to_features = nn.ModuleList([
            nn.Sequential(_RMSNorm(dim_in), nn.Linear(dim_in, dim)) for dim_in in self.dim_inputs
        ])

    def forward(self, x):
        parts = x.split(self.dim_inputs, dim=-1)
        return torch.stack([net(part) for part, net in zip(parts, self.to_features)], dim=-2)


class _MaskEstimator(nn.Module):
    def __init__(self, dim: int, dim_inputs, depth: int, dim_hidden: int):
        super().__init__()
        self.to_freqs = nn.ModuleList()
        for dim_in in dim_inputs:
            dims = (dim, *((dim_hidden,) * depth), dim_in * 2)
            layers = []
            for index, (dim_a, dim_b) in enumerate(zip(dims[:-1], dims[1:])):
                layers.append(nn.Linear(dim_a, dim_b))
                if index < len(dims) - 2:
                    layers.append(nn.Tanh())
            self.to_freqs.append(nn.Sequential(nn.Sequential(*layers), nn.GLU(dim=-1)))

    def forward(self, x):
        bands = x.unbind(dim=-2)
        return torch.cat([net(band) for band, net in zip(bands, self.to_freqs)], dim=-1)


class MelBandRoformer(nn.Module):
    """Inference only. `forward` takes (batch, channels, samples) at 44.1 kHz and
    returns (batch, stems, channels, samples)."""

    def __init__(self, config: dict):
        super().__init__()
        dim = config["dim"]
        self.audio_channels = 2 if config["stereo"] else 1
        self.num_stems = config["num_stems"]

        time_rotary = _Rotary(config["dim_head"])
        freq_rotary = _Rotary(config["dim_head"])

        def transformer(depth, rotary):
            return _Transformer(
                dim, depth, config["heads"], config["dim_head"], config["ff_inner"], rotary,
                config["norm_output"],
            )

        self.layers = nn.ModuleList([
            nn.ModuleList([
                transformer(config["time_transformer_depth"], time_rotary),
                transformer(config["freq_transformer_depth"], freq_rotary),
            ])
            for _ in range(config["depth"])
        ])

        freqs_per_band = _freqs_per_band(config["num_bands"])
        num_freqs = freqs_per_band.shape[1]
        freq_indices = torch.arange(num_freqs).expand(config["num_bands"], -1)[freqs_per_band]
        if self.audio_channels == 2:
            # Channels are interleaved along the frequency axis.
            freq_indices = (freq_indices[:, None] * 2 + torch.arange(2)).reshape(-1)
        self.register_buffer("freq_indices", freq_indices, persistent=False)
        self.register_buffer("num_bands_per_freq", freqs_per_band.sum(dim=0), persistent=False)

        dim_inputs = tuple(2 * count * self.audio_channels for count in freqs_per_band.sum(dim=1).tolist())
        self.band_split = _BandSplit(dim, dim_inputs)
        self.mask_estimators = nn.ModuleList([
            _MaskEstimator(dim, dim_inputs, config["mask_estimator_depth"], config["mask_estimator_hidden"])
            for _ in range(self.num_stems)
        ])

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        batch, channels, length = audio.shape
        if channels != self.audio_channels:
            raise ValueError(f"The model takes {self.audio_channels} channel(s), got {channels}.")
        window = torch.hann_window(STFT_WIN, device=audio.device)
        stft_args = dict(n_fft=STFT_N_FFT, hop_length=STFT_HOP, win_length=STFT_WIN, window=window, normalized=False)

        spec = torch.stft(audio.reshape(batch * channels, length).float(), return_complex=True, **stft_args)
        num_freqs, frames = spec.shape[-2:]
        # (batch, channels, freqs, frames, 2) -> (batch, freqs * channels, frames, 2)
        spec = torch.view_as_real(spec).reshape(batch, channels, num_freqs, frames, 2)
        spec = spec.permute(0, 2, 1, 3, 4).reshape(batch, num_freqs * channels, frames, 2)

        x = spec[:, self.freq_indices]
        x = x.permute(0, 2, 1, 3).reshape(batch, frames, -1)
        x = self.band_split(x)

        bands, dim = x.shape[-2:]
        for time_transformer, freq_transformer in self.layers:
            x = x.transpose(1, 2).reshape(batch * bands, frames, dim)
            x = time_transformer(x)
            x = x.reshape(batch, bands, frames, dim).transpose(1, 2).reshape(batch * frames, bands, dim)
            x = freq_transformer(x)
            x = x.reshape(batch, frames, bands, dim)

        stems = len(self.mask_estimators)
        masks = torch.stack([estimator(x) for estimator in self.mask_estimators], dim=1)
        masks = masks.float().reshape(batch, stems, frames, -1, 2).permute(0, 1, 3, 2, 4).contiguous()
        masks = torch.view_as_complex(masks)

        spec = torch.view_as_complex(spec.contiguous()).unsqueeze(1)
        # A bin that sits in several bands gets the mean of their masks.
        scatter_indices = self.freq_indices.view(1, 1, -1, 1).expand(batch, stems, -1, frames)
        summed = torch.zeros(
            batch, stems, num_freqs * channels, frames, dtype=spec.dtype, device=spec.device,
        ).scatter_add_(2, scatter_indices, masks)
        denom = self.num_bands_per_freq.repeat_interleave(channels).view(-1, 1).clamp(min=1e-8)
        spec = spec * (summed / denom)

        spec = spec.reshape(batch, stems, num_freqs, channels, frames).permute(0, 1, 3, 2, 4)
        spec = spec.reshape(batch * stems * channels, num_freqs, frames).clone()
        spec[:, 0] = 0.0
        out = torch.istft(spec, return_complex=False, length=length, **stft_args)
        return out.reshape(batch, stems, channels, length)


# --------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------

def _count(keys, prefix: str) -> int:
    """How many numbered children `prefix` has: prefix0., prefix1., ..."""
    indices = set()
    for key in keys:
        if key.startswith(prefix):
            head = key[len(prefix):].split(".", 1)[0]
            if head.isdigit():
                indices.add(int(head))
    return len(indices)


def _clean_state_dict(state_dict: dict) -> dict:
    for wrapper in ("state_dict", "model_state_dict", "model", "state"):
        inner = state_dict.get(wrapper) if isinstance(state_dict, dict) else None
        if isinstance(inner, dict) and inner:
            state_dict = inner
            break
    cleaned = {}
    for key, value in state_dict.items():
        if not torch.is_tensor(value):
            continue
        key = key.replace("_orig_mod.", "")
        for prefix in ("module.", "model."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        # The rotary frequencies: constants, recomputed in `_Rotary`.
        if ".rotary_embed." in key:
            continue
        cleaned[key] = value
    return cleaned


def _config_from_state_dict(state_dict: dict) -> dict:
    """The architecture, read from the shapes of the weights.

    The published models differ in width, depth, stems and stereo, and each comes
    with a yaml that says so. Reading it from the weights means the user needs
    only the one file.
    """
    keys = list(state_dict)
    if "band_split.to_features.0.1.weight" not in state_dict or not _count(keys, "mask_estimators."):
        raise ValueError("not a Mel-Band Roformer checkpoint")
    if _count(keys, "layers.0.") != 2:
        raise ValueError("this Mel-Band Roformer variant (linear attention layers) is not supported")

    attention = "layers.0.0.layers.0.0."
    dim = state_dict["band_split.to_features.0.1.weight"].shape[0]
    heads = state_dict[attention + "to_gates.weight"].shape[0]
    num_bands = _count(keys, "band_split.to_features.")
    band_dims = [state_dict[f"band_split.to_features.{index}.1.weight"].shape[1] for index in range(num_bands)]

    freqs = _freqs_per_band(num_bands).sum(dim=1).tolist()
    if band_dims == [2 * count * 2 for count in freqs]:
        stereo = True
    elif band_dims == [2 * count for count in freqs]:
        stereo = False
    else:
        raise ValueError(
            "the checkpoint's bands do not match a 44.1 kHz / 2048-point STFT, the only setup supported"
        )

    estimator = "mask_estimators.0.to_freqs.0.0."
    estimator_linears = sorted(
        int(key[len(estimator):].split(".")[0]) for key in keys
        if key.startswith(estimator) and key.endswith(".weight")
    )
    return {
        "dim": dim,
        "depth": _count(keys, "layers."),
        "time_transformer_depth": _count(keys, "layers.0.0.layers."),
        "freq_transformer_depth": _count(keys, "layers.0.1.layers."),
        "heads": heads,
        "dim_head": state_dict[attention + "to_qkv.weight"].shape[0] // 3 // heads,
        "ff_inner": state_dict["layers.0.0.layers.0.1.net.1.weight"].shape[0],
        "norm_output": "layers.0.0.norm.gamma" in state_dict,
        "num_bands": num_bands,
        "stereo": stereo,
        "num_stems": _count(keys, "mask_estimators."),
        "mask_estimator_depth": len(estimator_linears) - 1,
        "mask_estimator_hidden": state_dict[estimator + "0.weight"].shape[0],
    }


def build_model(state_dict: dict) -> MelBandRoformer:
    """A model in float32 on the CPU, from a checkpoint's contents."""
    state_dict = _clean_state_dict(state_dict)
    config = _config_from_state_dict(state_dict)
    model = MelBandRoformer(config)
    # Strict: a key that does not fit means the network above is not the one the
    # file was trained as, and the output would be noise rather than an error.
    model.load_state_dict({key: value.float() for key, value in state_dict.items()}, strict=True)
    model.eval()
    model.config = config
    return model


# --------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------

def chunk_count(length: int, overlap: int) -> int:
    overlap = max(2, int(overlap))
    step = CHUNK_SIZE // overlap
    border = CHUNK_SIZE - step
    if length > 2 * border:
        length += 2 * border
    return 1 + math.ceil(max(0, length - CHUNK_SIZE) / step)


def _fade_window(fade: int) -> torch.Tensor:
    window = torch.ones(CHUNK_SIZE)
    window[:fade] = torch.linspace(0, 1, fade)
    window[-fade:] = torch.linspace(1, 0, fade)
    return window


@torch.no_grad()
def run_model(model: MelBandRoformer, mix: torch.Tensor, overlap: int = 4, on_chunk=None) -> torch.Tensor:
    """The model's first stem for `mix` (channels, samples) at 44.1 kHz.

    Overlapping eight-second chunks, cross-faded: the `demix` of
    Music-Source-Separation-Training, which the models are published against,
    with one difference. That loop goes on until a chunk *starts* past the end,
    so its last `overlap - 1` chunks hold ever less audio; this one stops at the
    first chunk that reaches the end. With the reflected border those chunks only
    covered padding that is cut off anyway. Without it (audio shorter than two
    borders, which is most clips here) they were blended into the tail, and a
    chunk that starts inside a reverb tail cannot tell that it is one.
    `mix` must have the model's channel count. The result is on the CPU.
    """
    device = next(model.parameters()).device
    mix = mix.detach().to("cpu", torch.float32)
    length = mix.shape[-1]
    if length == 0:
        return mix.clone()
    # Not 1: chunks that only touch leave every chunk after the first without
    # the context before it.
    overlap = max(2, int(overlap))
    step = CHUNK_SIZE // overlap
    border = CHUNK_SIZE - step
    fade = CHUNK_SIZE // 10
    window = _fade_window(fade)

    padded = length > 2 * border
    if padded:
        mix = F.pad(mix[None], (border, border), mode="reflect")[0]
    total = mix.shape[-1]

    result = torch.zeros_like(mix)
    counter = torch.zeros(total)
    use_amp = device.type == "cuda"
    start = 0
    last = False
    while not last:
        last = start + CHUNK_SIZE >= total
        part = mix[:, start:start + CHUNK_SIZE]
        part_length = part.shape[-1]
        if part_length < CHUNK_SIZE:
            mode = "reflect" if part_length > CHUNK_SIZE // 2 else "constant"
            part = F.pad(part[None], (0, CHUNK_SIZE - part_length), mode=mode)[0]
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(part[None].to(device))[0, 0]
        out = out.to("cpu", torch.float32)

        chunk_window = window
        first = start == 0
        if first or last:
            chunk_window = window.clone()
            if first:
                chunk_window[:fade] = 1
            if last:
                chunk_window[-fade:] = 1
        result[:, start:start + part_length] += out[:, :part_length] * chunk_window[:part_length]
        counter[start:start + part_length] += chunk_window[:part_length]
        start += step
        if on_chunk is not None:
            on_chunk()

    result = (result / counter).nan_to_num_(nan=0.0)
    if padded:
        result = result[:, border:-border]
    return result


def apply_model(model: MelBandRoformer, mix: torch.Tensor, overlap: int = 4, on_chunk=None) -> torch.Tensor:
    """`run_model` for a `mix` of any channel count: the result has the same."""
    channels = mix.shape[0]
    if model.audio_channels == 2 and channels == 2:
        return run_model(model, mix, overlap, on_chunk)
    # Anything else goes one channel at a time. A stereo model is given a mono
    # signal as the same thing on both sides.
    results = []
    for index in range(channels):
        channel = mix[index:index + 1]
        if model.audio_channels == 2:
            results.append(run_model(model, channel.repeat(2, 1), overlap, on_chunk).mean(dim=0, keepdim=True))
        else:
            results.append(run_model(model, channel, overlap, on_chunk))
    return torch.cat(results)


# --------------------------------------------------------------------------
# What the node calls
# --------------------------------------------------------------------------

def _resample(waveform: torch.Tensor, source: int, target: int) -> torch.Tensor:
    if source == target:
        return waveform
    import torchaudio

    return torchaudio.functional.resample(waveform, source, target)


def _fit_length(waveform: torch.Tensor, length: int) -> torch.Tensor:
    if waveform.shape[-1] > length:
        return waveform[..., :length]
    if waveform.shape[-1] < length:
        return F.pad(waveform, (0, length - waveform.shape[-1]))
    return waveform


def _load_model(path: str) -> MelBandRoformer:
    import comfy.utils

    try:
        return build_model(comfy.utils.load_torch_file(path, safe_load=True))
    except (ValueError, RuntimeError, KeyError) as error:
        raise ValueError(f"Cannot use {path} as a Mel-Band Roformer model: {error}") from error


def clean(audio: dict, model_paths, overlap: int = 4):
    """Run the models at `model_paths` over a ComfyUI AUDIO, one after another.

    Returns (cleaned, removed) as AUDIO dicts in the input's sample rate, channel
    count and length; `removed` is the input minus `cleaned`. One model is on the
    device at a time.
    """
    import comfy.model_management as model_management
    import comfy.utils

    waveform = audio["waveform"]
    sample_rate = int(audio["sample_rate"])
    if waveform.ndim == 2:
        waveform = waveform[None]
    original = waveform.detach().to("cpu", torch.float32)
    model_paths = [path for path in model_paths if path]
    if not model_paths or original.shape[-1] == 0:
        return (
            {"waveform": original, "sample_rate": sample_rate},
            {"waveform": torch.zeros_like(original), "sample_rate": sample_rate},
        )

    mixes = [_resample(item, sample_rate, SAMPLE_RATE) for item in original]
    current = list(mixes)
    device = model_management.get_torch_device()
    # One pass per item is the usual case. A mono model on stereo input makes two
    # and is not known before the model is read; the bar then just fills early.
    per_stage = sum(chunk_count(item.shape[-1], overlap) for item in mixes)
    progress = comfy.utils.ProgressBar(per_stage * len(model_paths))

    def on_chunk():
        progress.update(1)
        model_management.throw_exception_if_processing_interrupted()

    for path in model_paths:
        model = _load_model(path)
        weights = sum(parameter.numel() for parameter in model.parameters()) * 4
        # The weights plus room for one chunk's activations (about 1 GB measured
        # for the 384-wide models under autocast).
        model_management.free_memory(weights + 2 * 1024 ** 3, device)
        logging.info(
            "MiniMax H3 Easy: voice clean with %s (dim %s, depth %s, %s, %s stem(s)) on %s",
            path, model.config["dim"], model.config["depth"],
            "stereo" if model.config["stereo"] else "mono", model.config["num_stems"], device,
        )
        try:
            model.to(device)
            current = [apply_model(model, item, overlap, on_chunk) for item in current]
        finally:
            model.to("cpu")
            del model
            model_management.soft_empty_cache()

    cleaned = []
    removed = []
    length = original.shape[-1]
    for mix, result in zip(mixes, current):
        cleaned.append(_fit_length(_resample(result, SAMPLE_RATE, sample_rate), length))
        # Subtracted at 44.1 kHz, so `removed` holds what the models took out and
        # not what resampling there and back changed.
        removed.append(_fit_length(_resample(mix - result, SAMPLE_RATE, sample_rate), length))
    return (
        {"waveform": torch.stack(cleaned), "sample_rate": sample_rate},
        {"waveform": torch.stack(removed), "sample_rate": sample_rate},
    )
