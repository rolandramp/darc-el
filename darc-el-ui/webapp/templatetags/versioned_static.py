"""The address of a static file, with a version of its content."""

import hashlib
from pathlib import Path

from django import template
from django.contrib.staticfiles import finders
from django.templatetags.static import static

register = template.Library()


@register.simple_tag
def versioned_static(path: str) -> str:
    """Another content gives another address. The server sends no caching rules, so a browser may
    otherwise keep using its copy of the file after an update."""
    content = Path(finders.find(path)).read_bytes()
    return f"{static(path)}?v={hashlib.sha256(content).hexdigest()[:12]}"
