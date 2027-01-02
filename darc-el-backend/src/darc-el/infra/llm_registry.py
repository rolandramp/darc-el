"""The registry file and its secrets file on disk: reading, saving with revision conflicts, keys.

The backend owns both files. A save replaces the whole registry file, and is refused when the
file changed since `base_revision` (like a Prompt Set save) or when the new registry is invalid;
nothing is written then. The secrets file (llm_secrets.yaml next to the registry file, kept out
of git) maps a Provider name to its key; a Provider removed from the registry loses its key.
"""

from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path
from typing import Any

import yaml
from infra.errors import Conflict, NotFound
from infra.files import write_atomically
from infra.llm import LLMRegistryFileConfig, OpenAIClientService, validation_message
from pydantic import ValidationError

SECRETS_FILE_NAME = "llm_secrets.yaml"
ROUTERS_FOLDER_NAME = "llama"
SECRETS_PATH_ENV = "LLM_SECRETS_PATH"
REGISTRY_HEADER = (
    "# The Model Registry. The backend rewrites this file when it is edited on the UI's Models\n"
    "# page (comments are not kept). A Provider's api_key is empty or a ${VAR} environment\n"
    "# reference; keys entered on the Models page live in llm_secrets.yaml, never here.\n"
)
SECRETS_HEADER = (
    "# API keys entered on the UI's Models page, by Provider name. Written by the backend;\n"
    "# keep this file out of git and out of images.\n"
)


class RegistryConflict(Conflict):
    """The registry file changed on disk since the editor loaded it."""


def text_revision(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def parse_registry(raw: Any) -> LLMRegistryFileConfig:
    """Raises ValueError, with a readable message, for anything that is not a valid registry."""
    if not isinstance(raw, dict):
        raise ValueError("the LLM registry must be a YAML object")
    try:
        return LLMRegistryFileConfig.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(validation_message(exc)) from exc


def registry_document(config: LLMRegistryFileConfig) -> dict[str, Any]:
    """The registry as written to the file: defaults first, unset optional fields left out."""
    document: dict[str, Any] = {
        "default_model": config.default_model,
        "default_embedding_model": config.default_embedding_model,
    }
    if config.default_ocr_model:
        document["default_ocr_model"] = config.default_ocr_model
    document["providers"] = {
        name: provider.model_dump(exclude_defaults=True)
        for name, provider in config.providers.items()
    }
    document["models"] = {
        name: model.model_dump(exclude_defaults=True) for name, model in config.models.items()
    }
    return document


class LlmRegistryFile:
    """The registry file at `path`, and its secrets file."""

    def __init__(self, path: str | Path, secrets_path: str | Path | None = None) -> None:
        self.path = Path(path)
        # Held during a save, which can take a while (see `infra.registry_save`).
        self.saving = threading.Lock()
        # Routers that have not confirmed the settings file in the folder since it was written, by
        # Provider name, with the earlier contents that they may still run. One that was started
        # meanwhile runs the file in the folder, which the backend doesn't notice.
        self.unconfirmed_router_files: dict[str, list[bytes | None]] = {}
        configured = os.getenv(SECRETS_PATH_ENV, "").strip()
        if secrets_path is not None:
            self.secrets_path = Path(secrets_path)
        elif configured:
            self.secrets_path = Path(configured)
        else:
            self.secrets_path = self.path.with_name(SECRETS_FILE_NAME)

    @property
    def routers_folder(self) -> Path:
        """Where the llama.cpp routers' settings files go (see `infra.llama_routers`)."""
        return self.path.with_name(ROUTERS_FOLDER_NAME)

    # -- the registry

    def read_text(self) -> str:
        if not self.path.exists():
            raise ValueError(f"LLM config file not found: {self.path}")
        return self.path.read_text(encoding="utf-8")

    def read(self) -> tuple[LLMRegistryFileConfig, str]:
        """The registry and its revision. Raises ValueError for a missing or invalid file."""
        text = self.read_text()
        try:
            raw = yaml.safe_load(text) or {}
        except yaml.YAMLError as exc:
            raise ValueError(f"Failed to parse YAML at {self.path}: {exc}") from exc
        try:
            config = parse_registry(raw)
        except ValueError as exc:
            raise ValueError(f"Invalid LLM config at {self.path}: {exc}") from exc
        return config, text_revision(text)

    def load(self) -> LLMRegistryFileConfig:
        return self.read()[0]

    def revision(self) -> str:
        return text_revision(self.read_text())

    def check(self, raw: Any, base_revision: str) -> LLMRegistryFileConfig:
        """The registry that a save of raw would write. Raises RegistryConflict when the file is no
        longer at base_revision and ValueError when raw is not a valid registry."""
        current = self.revision()
        if current != base_revision:
            raise RegistryConflict(
                f"{self.path.name} changed since it was opened "
                f"(revision {current}, not {base_revision}); reload the page and edit again"
            )
        return parse_registry(raw)

    def save(self, raw: Any, base_revision: str) -> tuple[LLMRegistryFileConfig, str]:
        """Replace the registry. Returns the saved registry and its new revision.

        Raises what `check` raises, and OSError when a file can't be written; nothing is changed
        then. Keys of Providers that are gone are removed from the secrets file.
        """
        config = self.check(raw, base_revision)
        text = REGISTRY_HEADER + yaml.safe_dump(
            registry_document(config), sort_keys=False, allow_unicode=True
        )
        secrets = self.secrets()
        kept = {name: key for name, key in secrets.items() if name in config.providers}
        before = self.path.read_bytes()
        write_atomically(self.path, text.encode("utf-8"))
        if kept != secrets:
            try:
                self._write_secrets(kept)
            except OSError:
                write_atomically(self.path, before)
                raise
        return config, text_revision(text)

    # -- the secrets

    def secrets(self) -> dict[str, str]:
        """Provider name → key; none when the file does not exist yet."""
        if not self.secrets_path.exists():
            return {}
        try:
            raw = yaml.safe_load(self.secrets_path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise ValueError(f"Failed to parse YAML at {self.secrets_path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"{self.secrets_path} must map Provider names to keys")
        return {str(name): str(key).strip() for name, key in raw.items() if str(key or "").strip()}

    def _write_secrets(self, secrets: dict[str, str]) -> None:
        text = SECRETS_HEADER + (yaml.safe_dump(secrets, sort_keys=True) if secrets else "")
        write_atomically(self.secrets_path, text.encode("utf-8"), private=True)

    def set_secret(self, provider: str, api_key: str) -> None:
        """Store a Provider's key. Raises NotFound for an unregistered Provider."""
        api_key = api_key.strip()
        if not api_key:
            raise ValueError("the API key must not be empty")
        if any(character.isspace() for character in api_key):
            raise ValueError("the API key must not contain spaces or line breaks")
        if provider not in self.load().providers:
            raise NotFound(f"no Provider '{provider}' in the registry")
        self._write_secrets(self.secrets() | {provider: api_key})

    def delete_secret(self, provider: str) -> bool:
        """Forget a Provider's key; False when it had none in the secrets file."""
        secrets = self.secrets()
        if provider not in secrets:
            return False
        del secrets[provider]
        self._write_secrets(secrets)
        return True

    # -- the live registry

    def client_service(self, **options: Any) -> OpenAIClientService:
        return OpenAIClientService(registry_config=self.load(), secrets=self.secrets(), **options)
