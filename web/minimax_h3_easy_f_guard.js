// Fork-only. The single way the editor calls a prompt-optimizer route.
//
// The server refuses every optimizer route that does not carry a per-process
// token (optimizer_guard.py), and hands that token out only through
// GET prompt_optimizer_settings, which a cross-origin page cannot read. Kept
// in its own file so the upstream UI script needs only an import and a call.
import { api } from "../../scripts/api.js";

// Duplicated in optimizer_guard.py (TOKEN_HEADER).
export const PROMPT_OPTIMIZER_TOKEN_HEADER = "X-MiniMax-H3-Easy-Token";
const SETTINGS_ENDPOINT = "/minimax_h3_easy/prompt_optimizer_settings";

let routeToken = "";

/** Called by whoever fetched the settings, so the token is not fetched twice. */
export function rememberPromptOptimizerToken(value) {
    routeToken = String(value || "");
}

async function refreshToken() {
    try {
        const response = await api.fetchApi(SETTINGS_ENDPOINT);
        const data = await response.json().catch(() => ({}));
        routeToken = String(data?.token || "");
    } catch (error) {
        routeToken = "";
    }
}

/**
 * `api.fetchApi` with the token attached.
 *
 * The token dies with the server process, so a page that outlived a restart
 * gets a 403 on its first call: the token is fetched again and the call is
 * repeated once. A new call to an optimizer route must go through here, not
 * `api.fetchApi`. A call that waits on a model passes `timeoutMs: null`
 * itself: ComfyUI frontend 1.55+ otherwise aborts it after 60 s.
 */
export async function callPromptOptimizerRoute(endpoint, options = {}, retry = true) {
    if (!routeToken) await refreshToken();
    const response = await api.fetchApi(endpoint, {
        ...options,
        headers: { ...(options.headers || {}), [PROMPT_OPTIMIZER_TOKEN_HEADER]: routeToken },
    });
    if (response.status !== 403 || !retry) return response;
    routeToken = "";
    return callPromptOptimizerRoute(endpoint, options, false);
}
