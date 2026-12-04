"""Who may call the prompt-optimizer routes, and where they may send this process.

Fork-only, and kept out of nodes.py on purpose: upstream rewrites that file
freely, and everything here hangs off it through a handful of one-line hooks
(`_normalize_prompt_optimizer_config`, `_normalize_optimizer_base_url`,
`_optimizer_http_json`, `_unload_ollama_model`, the route handlers). Nothing in
this module imports nodes.py.

Two separate questions are answered here:

- `request_problem` / `refusal`: is this HTTP request from the editor page of
  this ComfyUI? The routes write the settings file, spend the API key and read
  media off the disk, and ComfyUI has no login.
- `destination_problem` / `http_request`: may this process connect to that URL?
  The answer is an owner-held allowlist in prompt_optimizer.json that no route
  and no workflow can change.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import logging
import os
import re
import secrets
import urllib.parse
from collections.abc import Mapping, Sequence
from typing import Any

import requests

# Every optimizer route wants this header, and only a page served by this
# ComfyUI can know its value: it is minted per process and handed out by
# GET prompt_optimizer_settings, which a cross-origin page cannot read. A custom
# header also makes the request non-simple, so a browser preflights it instead
# of just sending it. Duplicated in web/minimax_h3_easy_f_guard.js.
TOKEN_HEADER = "X-MiniMax-H3-Easy-Token"
ROUTE_TOKEN = secrets.token_urlsafe(32)

# Extra Host names the routes answer to, for a reverse proxy on this machine.
ALLOWED_HOSTS_KEY = "allowed_hosts"
# The origins (`scheme://host:port`) an HTTP backend may be sent to. Without
# this, whoever reaches the settings route chooses where this process sends the
# API key, the prompt and the references, and gets the reply back - a
# server-side request forgery, which is what ComfyUI-LLM-Widget was flagged for
# on the Comfy Registry over the same shape of route. The default covers the
# local servers this is used with, on their default ports, and the two vendors
# the formats name.
ALLOWED_API_URLS_KEY = "allowed_api_urls"
DEFAULT_ALLOWED_API_URLS = (
    "http://localhost:1234",  # LM Studio
    "http://localhost:11434",  # Ollama
    "http://localhost:8080",  # llama.cpp server
    "http://localhost:8000",  # vLLM
    "https://api.openai.com",
    "https://generativelanguage.googleapis.com",
)
# Hand-edited only: the settings route never takes these from a request.
OWNER_KEYS = (ALLOWED_HOSTS_KEY, ALLOWED_API_URLS_KEY)

CONFIG_FILENAME = "prompt_optimizer.json"


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


# --------------------------------------------------------------------------- #
# Settings: the owner's keys, and what the editor may see and send
# --------------------------------------------------------------------------- #


def normalize_base_url(api_url: str) -> str:
    base = str(api_url or "").strip()
    if not base:
        raise ValueError("Prompt optimization API URL is required")
    if not re.match(r"^[a-z][a-z0-9+.-]*://", base, flags=re.I):
        # A bare `host:port` gets the scheme its host implies: a local server
        # speaks plain HTTP, anything out on the internet is HTTPS. Any other
        # scheme is kept as written and refused by `url_origin`.
        host = (urllib.parse.urlsplit("//" + base).hostname or "").lower()
        local = host == "localhost" or (
            _is_ip_literal(host) and (ipaddress.ip_address(host).is_loopback or ipaddress.ip_address(host).is_private)
        )
        base = ("http://" if local else "https://") + base
    parsed = urllib.parse.urlsplit(base)
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), parsed.query, ""))


# DNS labels, with the underscore some internal names carry; an IDN arrives punycoded.
_HOSTNAME_RE = re.compile(
    r"[a-z0-9_](?:[a-z0-9_-]*[a-z0-9_])?(?:\.[a-z0-9_](?:[a-z0-9_-]*[a-z0-9_])?)*\.?"
)


def url_origin(url: str) -> str:
    """`scheme://host:port` of a URL, in the one spelling the allowlist compares.

    Lowercased, the default port written out, an IPv6 literal bracketed, and
    every loopback address - `127.0.0.1`, `::1`, `localhost` - spelled
    `localhost`, so the list does not need three entries per local server.
    """
    parts = urllib.parse.urlsplit(str(url or "").strip())
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Only http and https URLs are accepted, not '{scheme or url}'")
    host = (parts.hostname or "").lower()
    if not host:
        raise ValueError(f"The URL '{url}' has no host")
    if not _is_ip_literal(host) and not _HOSTNAME_RE.fullmatch(host):
        raise ValueError(f"The URL '{url}' has an invalid host")
    try:
        port = parts.port
    except ValueError as exc:
        raise ValueError(f"The URL '{url}' has an invalid port") from exc
    port = port or (443 if scheme == "https" else 80)
    if _is_ip_literal(host):
        address = ipaddress.ip_address(host)
        if address.is_loopback:
            host = "localhost"
        elif address.is_link_local or address.is_unspecified or address.is_multicast:
            # Cloud metadata services live on link-local addresses, and nothing
            # that answers a chat request does. Not even the allowlist can
            # name these.
            raise ValueError(f"'{host}' is not an address an API server can have")
        elif address.version == 6:
            host = f"[{host}]"
    return f"{scheme}://{host}:{port}"


def allowed_origins(entries: Sequence[Any]) -> list[str]:
    """The allowlist as origins, keeping the order and dropping what is not a URL.

    An entry may be a bare `host:port` or carry a path (`.../v1`): only its
    origin matters, and it is completed the same way the API URL is.
    """
    origins: list[str] = []
    for entry in entries:
        text = str(entry or "").strip()
        if not text:
            continue
        try:
            origin = url_origin(normalize_base_url(text))
        except ValueError as exc:
            logging.warning("MiniMax H3 Easy: ignoring '%s' in %s: %s", text, ALLOWED_API_URLS_KEY, exc)
            continue
        if origin not in origins:
            origins.append(origin)
    return origins


def owner_settings(source: Mapping[str, Any] | None) -> dict[str, Any]:
    """The two hand-edited keys of a settings mapping, normalized."""
    source = source if isinstance(source, Mapping) else {}
    hosts = source.get(ALLOWED_HOSTS_KEY)
    destinations = source.get(ALLOWED_API_URLS_KEY)
    if not isinstance(destinations, (list, tuple)):
        # The key is missing from a file written before it existed: the default
        # list. An empty list, on the other hand, is the owner saying "nothing".
        destinations = DEFAULT_ALLOWED_API_URLS
    return {
        ALLOWED_HOSTS_KEY: [
            str(host).strip().lower() for host in (hosts if isinstance(hosts, (list, tuple)) else [])
            if str(host).strip()
        ],
        ALLOWED_API_URLS_KEY: allowed_origins(destinations),
    }


def stored_owner_settings() -> dict[str, Any]:
    """The owner's keys as the file on disk has them right now.

    Read here rather than through nodes.py so the checks below never depend on
    what a caller chose to pass in. The file is replaced atomically when it is
    written, so a read needs no lock.
    """
    path = os.path.join(os.path.dirname(os.path.realpath(__file__)), CONFIG_FILENAME)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (FileNotFoundError, json.JSONDecodeError, OSError, TypeError, ValueError):
        payload = None
    return owner_settings(payload)


def public_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    """The settings as the editor may see them.

    The API key goes in and never comes back out: the dialog only needs to know
    that one is stored. `allowed_hosts` is not the editor's business at all.
    `allowed_api_urls` is not secret and goes through, so the dialog can show
    under the URL field where a request may be sent - but it is display only;
    `merge_update` never takes it from a request.
    """
    public = {key: value for key, value in settings.items() if key != ALLOWED_HOSTS_KEY}
    public["api_key_set"] = bool(str(public.get("api_key") or "").strip())
    public["api_key"] = ""
    return public


def merge_update(payload: Mapping[str, Any], stored: Mapping[str, Any]) -> dict[str, Any]:
    """What the settings dialog sent, with the parts it may not decide put back."""
    # On top of the stored settings, so a dialog that does not know a key
    # leaves it alone instead of resetting it.
    merged = {**stored, **payload}
    # What decides who may call the routes, and where they may send this
    # process, cannot be settable through one.
    for key in OWNER_KEYS:
        merged[key] = stored.get(key)
    # The dialog never had the key, so an untouched field means "as it was".
    if _truthy(payload.get("api_key_keep", False)):
        merged["api_key"] = stored.get("api_key", "")
    merged.pop("api_key_keep", None)
    merged.pop("api_key_set", None)
    return merged


# --------------------------------------------------------------------------- #
# Inbound: is this request from this ComfyUI's own editor page?
# --------------------------------------------------------------------------- #


def request_problem(request, token: bool = True) -> str:
    """Why this request may not use the optimizer routes, or "" when it may.

    Three things establish "the editor page sent this":

    - the page is same-origin: no cross-site fetch metadata, and an `Origin`
      that names the host it was sent to. ComfyUI has a middleware for this,
      but only for loopback, and not at all under `--enable-cors-header`;
    - the `Host` of a connection from this machine is an address or
      `localhost`. A DNS name there is what a rebinding page looks like: it is
      same-origin with itself, so the first check and the token both pass it;
    - the request carries the per-process token (every route but the one that
      hands it out).
    """
    headers = request.headers
    if str(headers.get("Sec-Fetch-Site") or "").lower() == "cross-site":
        return "Cross-site requests are not accepted"
    host = urllib.parse.urlsplit("//" + str(headers.get("Host") or "").strip().lower())
    origin_header = str(headers.get("Origin") or "").strip().lower()
    if origin_header:
        origin = urllib.parse.urlsplit(origin_header)
        same = bool(origin.hostname) and origin.hostname == host.hostname
        try:
            # A proxy may drop the port on one side, so it only counts when both have one.
            if same and origin.port is not None and host.port is not None:
                same = origin.port == host.port
        except ValueError:
            same = False
        if not same:
            return "The request's Origin does not match its Host"
    hostname = host.hostname or ""
    remote = str(getattr(request, "remote", "") or "")
    local_peer = _is_ip_literal(remote) and ipaddress.ip_address(remote).is_loopback
    if local_peer and hostname != "localhost" and not _is_ip_literal(hostname):
        if hostname not in stored_owner_settings()[ALLOWED_HOSTS_KEY]:
            return (
                f"Host '{hostname}' is not accepted from this machine. If ComfyUI is behind a local "
                f'reverse proxy, add it to "{ALLOWED_HOSTS_KEY}" in {CONFIG_FILENAME}.'
            )
    sent = str(headers.get(TOKEN_HEADER) or "").encode("utf-8", errors="replace")
    if token and not hmac.compare_digest(sent, ROUTE_TOKEN.encode("utf-8")):
        return "Missing or stale token. Reload the page."
    return ""


def refusal(request, token: bool = True):
    """The 403 for a request `request_problem` turns away, else None.

    Every optimizer route starts with this. `token=False` is for the one route
    that hands the token out.
    """
    problem = request_problem(request, token)
    if not problem:
        return None
    from aiohttp import web

    logging.warning("MiniMax H3 Easy: refused %s %s: %s", request.method, request.path, problem)
    return web.json_response({"ok": False, "forbidden": True, "error": problem}, status=403)


# --------------------------------------------------------------------------- #
# Outbound: may this process connect there?
# --------------------------------------------------------------------------- #


def destination_problem(url: str) -> str:
    """Why this process may not send a request to `url`, or "" when it may.

    Always judged against the file, never against a settings dict in flight: a
    list that arrived with a request is exactly what must not be believed.
    """
    try:
        origin = url_origin(url)
    except ValueError as exc:
        return str(exc)
    allowed = stored_owner_settings()[ALLOWED_API_URLS_KEY]
    if origin in allowed:
        return ""
    listed = ", ".join(allowed) if allowed else "none"
    return (
        f"{origin} is not an allowed API destination. Add it to \"{ALLOWED_API_URLS_KEY}\" in "
        f"{CONFIG_FILENAME} (next to nodes.py; only that file can change the list). Allowed now: {listed}"
    )


def check_destination(url: str) -> None:
    problem = destination_problem(url)
    if problem:
        raise ValueError(problem)


def http_request(method: str, url: str, timeout_seconds: float, **kwargs: Any) -> requests.Response:
    """The one way out. Every outbound request is checked here, whatever built it.

    The destination is checked against the URL asked for, so a 3xx is an error
    rather than a hop: following it would send the same headers - the API key
    among them - wherever the server pointed. `requests` follows redirects by
    default, hence `allow_redirects=False` and the explicit status check.
    """
    check_destination(url)
    response = requests.request(
        method, url, timeout=max(1.0, float(timeout_seconds)), allow_redirects=False, **kwargs,
    )
    if 300 <= response.status_code < 400:
        target = response.headers.get("Location") or "?"
        response.close()
        raise RuntimeError(
            f"The server redirected to {target}, and redirects are not followed: a request is only sent to "
            "the destination that was checked against the allowlist"
        )
    return response
