"""Prompts page: view the Prompt Set of each Property and edit its YAML file.

The backend owns the files in config/prompts/: it validates every save and refuses one
when the file changed since the editor loaded it (base_revision).
"""

from __future__ import annotations

from typing import Any

from django.contrib import messages
from django.http import Http404
from django.shortcuts import redirect, render

from webapp.analysis_views import PROPERTIES, _call

PROPERTY_LABELS = dict(PROPERTIES)


def _context(**extra: Any) -> dict[str, Any]:
    return {"active_page": "prompts", **extra}


def prompts_page(request):
    data, error = _call("GET", "/prompt-sets")
    rows = []
    for row in (data or {}).get("prompt_sets", []):
        rows.append(row | {"label": PROPERTY_LABELS.get(row["property"], row["property"])})
    return render(request, "webapp/prompts.html", _context(prompt_sets=rows, list_error=error))


def prompt_set_page(request, prop: str):
    if prop not in PROPERTY_LABELS:
        raise Http404(f"unknown Property {prop!r}")
    context = _context(prop=prop, label=PROPERTY_LABELS[prop])

    if request.method == "POST":
        text = str(request.POST.get("text", ""))
        base_revision = str(request.POST.get("base_revision", ""))
        saved, error = _call(
            "PUT", f"/prompt-sets/{prop}", json={"text": text, "base_revision": base_revision}
        )
        if not error:
            messages.success(
                request,
                f"Saved {prop}.yaml: {saved.get('previous_version_tag') or '(invalid)'} → "
                f"{saved.get('version_tag')}.",
            )
            return redirect("prompt_set", prop=prop)
        # Keep the edited text, and the revision it was based on, so nothing is lost.
        context.update(editing=True, text=text, base_revision=base_revision, save_error=error)
        context["conflict"] = "returned 409:" in error
        return render(request, "webapp/prompt_set.html", context)

    data, error = _call("GET", f"/prompt-sets/{prop}")
    context["load_error"] = error
    if data:
        context.update(
            file=data,
            prompt_set=data.get("prompt_set"),
            text=data["text"],
            base_revision=data["revision"],
            # An invalid file can only be edited, not viewed field by field.
            editing=request.GET.get("edit") == "1" or not data.get("prompt_set"),
        )
    return render(request, "webapp/prompt_set.html", context)
