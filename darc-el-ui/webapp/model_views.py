"""Models page: the Model Registry's Providers, their keys and models, and the default models.

The backend owns the registry file and the secrets file. Every change here reads the registry,
changes it and saves the whole of it with the revision the page was loaded at, so a change made
elsewhere in the meantime is refused (409) instead of overwritten. API keys only travel from the
browser to the backend; the page shows where a key comes from, never the key.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from django.contrib import messages
from django.shortcuts import redirect, render

from webapp.analysis_views import _call
from webapp.model_parameters import (
    BLANK,
    CHAT_NOT_SENT,
    NOT_SENT,
    REASONING_EFFORTS,
    form_value,
)

ROLES = [("chat", "Chat"), ("embedding", "Embedding"), ("ocr", "OCR")]
ROLE_KEYS = {key for key, _ in ROLES}
DEFAULT_FIELDS = [
    ("default_model", "chat", "Chat model"),
    ("default_embedding_model", "embedding", "Embedding model"),
    ("default_ocr_model", "ocr", "OCR model"),
]
ENV_VAR = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# The Model Parameters each role declares (spec decision 2); a role-less model may declare the
# chat ones, all or none. Bounds as in the backend's ChatParameters / OcrParameters.
CHAT_PARAMETERS = (
    "temperature",
    "max_tokens",
    "use_json_schema",
    "top_p",
    "reasoning_effort",
    "seed",
    "presence_penalty",
    "top_k",
    "request_timeout",
)
ROLE_PARAMETERS = {
    "chat": CHAT_PARAMETERS,
    "": CHAT_PARAMETERS,
    "ocr": ("temperature", "max_tokens", "request_timeout"),
    "embedding": (),
}
# A form starts with these not sent, so a new chat model or a role change to chat has every
# nullable chat key but temperature. Only a value of theirs, or any of SETS_PARAMETERS (null
# included), means the form sets the model's parameters.
STARTS_NOT_SENT = ("top_p", "reasoning_effort", "seed", "presence_penalty", "top_k")
# OCR's temperature stays a required number (spec decision 1).
NOT_SENT_ROLES = ("chat", "")
SETS_PARAMETERS = ("temperature", "max_tokens", "request_timeout")
# The add form's checkbox starts ticked; this is a form convenience, not a fallback: what is
# saved is what the form sends.
NEW_PARAMETERS = {"use_json_schema": True}
STATE_BADGES = {"available": "status-ok", "not configured": "status-warn"}
# Probing calls every Provider with a 5 s timeout, in parallel.
STATUS_TIMEOUT = 30.0
# A save waits until the llama.cpp routers have reloaded, up to 65 s, and as long again when it is
# undone.
SAVE_TIMEOUT = 150.0


class ChangeRefused(ValueError):
    """The change can't be made to the registry as it is; nothing is sent to the backend."""


def _context(**extra: Any) -> dict[str, Any]:
    return {
        "active_page": "models",
        "roles": ROLES,
        "new_parameters": _shown_parameters(NEW_PARAMETERS),
        "reasoning_efforts": REASONING_EFFORTS,
        **extra,
    }


def _env_var_of(api_key: str) -> str:
    match = re.match(r"^\$\{(.+)\}$", api_key or "")
    return match.group(1) if match else ""


def _shown_parameters(parameters: dict[str, Any] | None) -> dict[str, Any]:
    """The values as the inputs show them: numbers as text, so 0.0 is shown and not blank.

    <key>_not_sent is true for a null temperature, and for any of STARTS_NOT_SENT that is null
    or not declared: a new chat model, or a model whose role is changed to chat, starts with
    those not sent.
    """
    parameters = parameters or {}
    shown: dict[str, Any] = {}
    for key, value in parameters.items():
        if key == "use_json_schema":
            shown[key] = bool(value)
        elif value is not None:
            shown[key] = str(value)
    if "temperature" in parameters and parameters["temperature"] is None:
        shown["temperature" + NOT_SENT] = True
    for key in STARTS_NOT_SENT:
        if parameters.get(key) is None:
            shown[key + NOT_SENT] = True
    return shown


def _provider_cards(registry: dict[str, Any], keys: dict[str, Any], status: dict[str, Any]):
    defaults = {registry.get(field) for field, _, _ in DEFAULT_FIELDS} - {None}
    live = status.get("providers", {})
    live_models = status.get("models", {})
    cards = []
    for name, provider in registry.get("providers", {}).items():
        probe = live.get(name, {})
        state = probe.get("state", "unknown")
        registered = [
            {
                "name": model_name,
                "role": model.get("role") or "",
                "parameters": _shown_parameters(model.get("parameters")),
                "listed": live_models.get(model_name, {}).get("listed"),
                "is_default": model_name in defaults,
            }
            for model_name, model in registry.get("models", {}).items()
            if model.get("provider") == name
        ]
        names = {model["name"] for model in registered}
        cards.append(
            {
                "name": name,
                "base_url": provider.get("base_url", ""),
                "env_var": _env_var_of(provider.get("api_key", "")),
                "requires_key": bool(provider.get("requires_key")),
                "profile": provider.get("profile") or "",
                "key": keys.get(name, {}),
                "state": state,
                "badge": STATE_BADGES.get(state, "status-fail"),
                "detail": probe.get("detail", ""),
                "models": registered,
                "suggestions": [m for m in probe.get("listed_models", []) if m not in names],
                "has_default": any(model["is_default"] for model in registered),
            }
        )
    return cards


def _default_pickers(registry: dict[str, Any], status: dict[str, Any]):
    live = status.get("providers", {})
    pickers = []
    for field, role, label in DEFAULT_FIELDS:
        options = []
        for model_name, model in registry.get("models", {}).items():
            if model.get("role") in (role, None, ""):
                state = live.get(model.get("provider"), {}).get("state", "unknown")
                options.append(
                    {"name": model_name, "provider": model.get("provider"), "state": state}
                )
        current = registry.get(field) or ""
        current_state = next((o["state"] for o in options if o["name"] == current), None)
        pickers.append(
            {
                "field": field,
                "label": label,
                "current": current,
                "options": options,
                "optional": field == "default_ocr_model",
                "warning": current and current_state not in (None, "available"),
                "current_state": current_state,
            }
        )
    return pickers


def models_page(request):
    if request.method == "POST":
        return _post(request)
    return render(request, "webapp/models.html", _page_context())


def _page_context(**extra: Any) -> dict[str, Any]:
    data, load_error = _call("GET", "/llm/registry")
    status, status_error = _call("GET", "/llm/status", timeout=STATUS_TIMEOUT)
    context = _context(load_error=load_error, status_error=status_error, **extra)
    if data:
        registry = data["registry"]
        context.update(
            revision=data["revision"],
            providers=_provider_cards(registry, data.get("keys", {}), status or {}),
            defaults=_default_pickers(registry, status or {}),
        )
    return context


# -- changes -------------------------------------------------------------------------------------


def _form_provider(post) -> dict[str, Any]:
    """A Provider entry from the form; the key itself is never part of it."""
    base_url = str(post.get("base_url", "")).strip()
    if not base_url:
        raise ChangeRefused("Enter the Provider's base URL.")
    entry: dict[str, Any] = {"base_url": base_url}
    env_var = str(post.get("env_var", "")).strip().removeprefix("${").removesuffix("}")
    if env_var:
        if not ENV_VAR.match(env_var):
            raise ChangeRefused(
                "The environment variable must be a name like OPENAI_API_KEY. "
                "Put the key itself in the API key field."
            )
        entry["api_key"] = f"${{{env_var}}}"
    if post.get("requires_key"):
        entry["requires_key"] = True
    profile = str(post.get("profile", "")).strip()
    if profile:
        entry["profile"] = profile
    return entry


def _form_parameters(post, role: str) -> dict[str, Any] | None:
    """The Model Parameters of `role` from the form; fields of other roles are ignored.

    A nullable parameter's "not sent" choice saves null: a ticked <key>_not_sent box for a
    number, the blank option for reasoning_effort. A blank number is left out, so a save that
    lacks a parameter gets the backend's error naming it. A form that sets nothing but the
    choices it starts with (STARTS_NOT_SENT not sent, the JSON schema box) gives the model no
    `parameters` at all, which a role-less model may have.
    """
    keys = ROLE_PARAMETERS.get(role, ())
    not_sent = CHAT_NOT_SENT if role in NOT_SENT_ROLES else ()
    parameters: dict[str, Any] = {}
    for key in keys:
        if key == "use_json_schema":
            parameters[key] = bool(post.get(key))
            continue
        try:
            value = form_value(post, key, not_sent)
        except ValueError as exc:
            raise ChangeRefused(str(exc)) from None
        if value is not BLANK:
            parameters[key] = value
    if not any(key in parameters for key in SETS_PARAMETERS) and not any(
        parameters.get(key) is not None for key in STARTS_NOT_SENT
    ):
        return None
    return parameters


def _form_role_and_parameters(post) -> tuple[str, dict[str, Any] | None]:
    role = str(post.get("role", "")).strip()
    if role and role not in ROLE_KEYS:
        raise ChangeRefused(f"Unknown role {role}.")
    return role, _form_parameters(post, role)


def _model_entry(
    provider: str, role: str, parameters: dict[str, Any] | None, saved: dict[str, Any]
) -> dict[str, Any]:
    """A model's entry from the form. The form has no field for the server settings of a model
    that is `saved` already, so they are kept."""
    entry: dict[str, Any] = {"provider": provider}
    if role:
        entry["role"] = role
    if "server" in saved:
        entry["server"] = saved["server"]
    if parameters is not None:
        entry["parameters"] = parameters
    return entry


def _add_provider(post) -> Callable[[dict[str, Any]], str]:
    name = str(post.get("name", "")).strip().lower()
    entry = _form_provider(post)

    def change(registry: dict[str, Any]) -> str:
        if not name:
            raise ChangeRefused("Enter a name for the Provider.")
        if name in registry["providers"]:
            raise ChangeRefused(f"There is already a Provider named {name}.")
        registry["providers"][name] = entry
        return f"Added the Provider {name}."

    return change


def _update_provider(post) -> Callable[[dict[str, Any]], str]:
    name = str(post.get("name", ""))
    entry = _form_provider(post)

    def change(registry: dict[str, Any]) -> str:
        if name not in registry["providers"]:
            raise ChangeRefused(f"No Provider named {name}.")
        # The form has no field for it.
        if "router" in registry["providers"][name]:
            entry["router"] = registry["providers"][name]["router"]
        registry["providers"][name] = entry
        return f"Saved the Provider {name}."

    return change


def _delete_provider(post) -> Callable[[dict[str, Any]], str]:
    name = str(post.get("name", ""))

    def change(registry: dict[str, Any]) -> str:
        if name not in registry["providers"]:
            raise ChangeRefused(f"No Provider named {name}.")
        del registry["providers"][name]
        gone = [m for m, model in registry["models"].items() if model.get("provider") == name]
        for model_name in gone:
            del registry["models"][model_name]
        suffix = f" and its models ({', '.join(gone)})" if gone else ""
        return f"Removed the Provider {name}{suffix}."

    return change


def _add_models(post) -> Callable[[dict[str, Any]], str]:
    provider = str(post.get("provider", ""))
    picked = [str(name).strip() for name in post.getlist("listed")]
    typed = re.split(r"[\n,]", str(post.get("manual", "")))
    names = list(dict.fromkeys(name.strip() for name in [*picked, *typed] if name.strip()))
    role, parameters = _form_role_and_parameters(post)

    def change(registry: dict[str, Any]) -> str:
        if provider not in registry["providers"]:
            raise ChangeRefused(f"No Provider named {provider}.")
        if not names:
            raise ChangeRefused("Tick a listed model or type a model name.")
        for name in names:
            saved = registry["models"].get(name, {})
            owner = saved.get("provider")
            if owner and owner != provider:
                raise ChangeRefused(f"The model {name} is already registered under {owner}.")
            # each model gets its own copy of the parameters
            copy = dict(parameters) if parameters is not None else None
            registry["models"][name] = _model_entry(provider, role, copy, saved)
        return f"Added to {provider}: {', '.join(names)}."

    return change


def _save_model(post) -> Callable[[dict[str, Any]], str]:
    """A model's role and the Model Parameters of that role, saved together, so a new role
    comes with its own parameters."""
    name = str(post.get("model", ""))
    role, parameters = _form_role_and_parameters(post)

    def change(registry: dict[str, Any]) -> str:
        model = registry["models"].get(name)
        if model is None:
            raise ChangeRefused(f"No model named {name}.")
        registry["models"][name] = _model_entry(model["provider"], role, parameters, model)
        return f"Saved {name}: role {role or 'any'}."

    return change


def _delete_model(post) -> Callable[[dict[str, Any]], str]:
    name = str(post.get("model", ""))

    def change(registry: dict[str, Any]) -> str:
        if name not in registry["models"]:
            raise ChangeRefused(f"No model named {name}.")
        del registry["models"][name]
        return f"Removed the model {name}."

    return change


def _save_defaults(post) -> Callable[[dict[str, Any]], str]:
    chosen = {field: str(post.get(field, "")).strip() for field, _, _ in DEFAULT_FIELDS}

    def change(registry: dict[str, Any]) -> str:
        for field, _, label in DEFAULT_FIELDS:
            value = chosen[field]
            if value:
                registry[field] = value
            elif field == "default_ocr_model":
                registry.pop(field, None)
            else:
                raise ChangeRefused(f"Choose a {label.lower()}.")
        return "Saved the default models."

    return change


REGISTRY_CHANGES: dict[str, Callable[[Any], Callable[[dict[str, Any]], str]]] = {
    "add_provider": _add_provider,
    "update_provider": _update_provider,
    "delete_provider": _delete_provider,
    "add_models": _add_models,
    "save_model": _save_model,
    "delete_model": _delete_model,
    "save_defaults": _save_defaults,
}


def _save_change(
    request, base_revision: str, change: Callable[[dict[str, Any]], str]
) -> tuple[str | None, str | None]:
    """(message, None) when saved, (None, error) otherwise. The backend's warnings about a saved
    change are shown on the page."""
    data, error = _call("GET", "/llm/registry")
    if error:
        return None, error
    registry = data["registry"]
    registry.setdefault("providers", {})
    registry.setdefault("models", {})
    try:
        message = change(registry)
    except ChangeRefused as exc:
        return None, str(exc)
    saved, error = _call(
        "PUT",
        "/llm/registry",
        timeout=SAVE_TIMEOUT,
        json={"registry": registry, "base_revision": base_revision},
    )
    if error:
        return None, error
    for warning in saved.get("warnings", []):
        messages.warning(request, warning)
    return message, None


def _report(request, message: str | None, error: str | None) -> None:
    if error:
        if "returned 409:" in error:
            error += " Your change was not saved: the page below shows the current registry."
        messages.error(request, f"Not saved: {error}")
    elif message:
        messages.success(request, message)


def _post(request):
    post = request.POST
    action = str(post.get("action", ""))
    base_revision = str(post.get("base_revision", ""))

    if action == "test_new":
        return _test_new(request)

    if action in REGISTRY_CHANGES:
        try:
            change = REGISTRY_CHANGES[action](post)
        except ChangeRefused as exc:
            _report(request, None, str(exc))
            return redirect("models")
        message, error = _save_change(request, base_revision, change)
        if not error and action == "add_provider" and str(post.get("api_key", "")).strip():
            name = str(post.get("name", "")).strip().lower()
            _, key_error = _call(
                "PUT", f"/llm/providers/{name}/secret", json={"api_key": post["api_key"]}
            )
            if key_error:
                message, error = None, f"the Provider was added, but its key was not: {key_error}"
        _report(request, message, error)
        return redirect("models")

    if action == "set_key":
        name = str(post.get("name", ""))
        api_key = str(post.get("api_key", "")).strip()
        if not api_key:
            _report(request, None, "Enter the API key.")
            return redirect("models")
        _, error = _call("PUT", f"/llm/providers/{name}/secret", json={"api_key": api_key})
        _report(request, f"Saved the API key for {name}.", error)
        return redirect("models")

    if action == "clear_key":
        name = str(post.get("name", ""))
        _, error = _call("DELETE", f"/llm/providers/{name}/secret")
        _report(request, f"Removed the stored API key for {name}.", error)
        return redirect("models")

    _report(request, None, f"Unknown action {action!r}.")
    return redirect("models")


def _test_new(request):
    """Probe a Provider that is not saved yet; the form keeps its values (but not the key)."""
    post = request.POST
    name = str(post.get("name", "")).strip().lower() or "new"
    new_provider = {
        "name": str(post.get("name", "")).strip(),
        "base_url": str(post.get("base_url", "")).strip(),
        "env_var": str(post.get("env_var", "")).strip(),
        "requires_key": bool(post.get("requires_key")),
        "profile": str(post.get("profile", "")).strip(),
    }
    body: dict[str, Any] = {"base_url": new_provider["base_url"]}
    if str(post.get("api_key", "")).strip():
        body["api_key"] = str(post["api_key"]).strip()
    body["requires_key"] = new_provider["requires_key"]
    result, error = _call("POST", f"/llm/providers/{name}/probe", json=body)
    if error is None and result:
        result["badge"] = STATE_BADGES.get(result.get("state", ""), "status-fail")
    return render(
        request,
        "webapp/models.html",
        _page_context(new_provider=new_provider, new_test=result, new_test_error=error),
    )
