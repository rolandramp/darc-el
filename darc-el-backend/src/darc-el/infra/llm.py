"""The Model Registry: the Providers the backend can call, and the models it uses from them.

A Provider is an OpenAI-compatible endpoint with a free name: a base URL and, when it needs one,
an API key. A model is a name a Provider serves, with an optional role (chat, embedding, OCR).
The registry file (config/llm_models.yaml) never holds a key itself: a Provider's `api_key` is
empty or a `${VAR}` reference to an environment variable, and a key entered on the UI's Models
page lives in the secrets file next to it, which wins over the environment variable.

A Provider that needs a key and has none is not configured: it is never called.

Each chat and OCR model declares its Model Parameters in a `parameters:` block whose keys depend
on its role. The registry is the only place these values live: the code holds no defaults, so a
chat or OCR model without all of its parameters makes the registry invalid. A chat
model's `temperature`, `top_p`, `reasoning_effort`, `seed`, `presence_penalty` and `top_k` may be
null, "not sent".
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import Any, Callable, Literal, TypeVar

from infra.errors import NotConfigured
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)

ProviderClientFactory = Callable[[str, str], Any]
ModelRole = Literal["chat", "embedding", "ocr"]
MODEL_ROLES: tuple[ModelRole, ...] = ("chat", "embedding", "ocr")
KeySource = Literal["secrets", "env", "none"]

PROVIDER_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
ENV_REFERENCE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")
DEFAULT_LABELS = {
    "default_model": ("default chat model", "chat"),
    "default_embedding_model": ("default embedding model", "embedding"),
    "default_ocr_model": ("default OCR model", "ocr"),
}


def normalize_base_url(base_url: str) -> str:
    """An OpenAI-compatible server URL ending in /v1, as the openai client expects."""
    normalized = base_url.strip().rstrip("/")
    if normalized.endswith("/v1"):
        return normalized
    return f"{normalized}/v1"


def env_reference(api_key: str) -> str | None:
    """The variable name of a `${VAR}` reference, or None for an empty one."""
    match = ENV_REFERENCE.match(api_key)
    return match.group(1) if match else None


class ProviderDefinition(BaseModel):
    """One Provider as the registry file states it."""

    model_config = ConfigDict(extra="forbid")

    base_url: str
    api_key: str = Field(default="", description="Empty, or a ${VAR} environment reference.")
    requires_key: bool = False
    profile: str | None = Field(
        default=None, description="The compose profile that starts this Provider, if any."
    )

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("base_url must not be empty")
        if not normalized.startswith(("http://", "https://")):
            raise ValueError(f"base_url must start with http:// or https://: {normalized}")
        return normalized

    @field_validator("api_key", mode="before")
    @classmethod
    def validate_api_key(cls, value: Any) -> str:
        normalized = str(value or "").strip()
        if normalized and env_reference(normalized) is None:
            raise ValueError(
                "api_key must be empty or a ${VAR} environment reference; enter the key "
                "itself on the Models page, which keeps it in the secrets file"
            )
        return normalized

    @field_validator("profile", mode="before")
    @classmethod
    def validate_profile(cls, value: Any) -> str | None:
        normalized = str(value or "").strip()
        return normalized or None

    @property
    def env_var(self) -> str | None:
        return env_reference(self.api_key)


def validation_message(exc: ValidationError, prefix: str = "") -> str:
    """The errors of a ValidationError, without pydantic's links and input echoes; `prefix`
    goes before each error's location."""
    parts = []
    for error in exc.errors():
        location = ".".join(str(part) for part in (prefix, *error.get("loc", ())) if part)
        message = str(error.get("msg", "")).removeprefix("Value error, ")
        parts.append(f"{location}: {message}" if location else message)
    return "; ".join(parts)


ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


class ChatParameters(BaseModel):
    """The Model Parameters of a chat model.

    `temperature`, `top_p`, `reasoning_effort`, `seed`, `presence_penalty` and `top_k` may be
    null, which means "not sent": the field is left out of the request and the provider's
    default applies. The keys are still required: a null must be written down.
    """

    model_config = ConfigDict(extra="forbid")

    temperature: float | None = Field(ge=0.0, le=2.0)
    max_tokens: int = Field(ge=1)
    use_json_schema: bool = Field(
        description="Whether to send the answer's JSON schema as response_format."
    )
    top_p: float | None = Field(gt=0.0, le=1.0)
    reasoning_effort: ReasoningEffort | None = Field(
        description="Which values a model accepts is left to its provider."
    )
    seed: int | None = Field(
        ge=0, description="Tells repeated runs apart; identical output is not promised."
    )
    presence_penalty: float | None = Field(
        ge=-2.0, le=2.0, description="0 is a sent value, unlike null."
    )
    top_k: int | None = Field(ge=1)
    request_timeout: float = Field(gt=0, description="Seconds to wait for one chat call.")


class OcrParameters(BaseModel):
    """The Model Parameters of an OCR model."""

    model_config = ConfigDict(extra="forbid")

    temperature: float = Field(ge=0.0, le=2.0)
    max_tokens: int = Field(ge=1)
    request_timeout: float = Field(gt=0, description="Seconds to wait for one page.")


ModelParameters = ChatParameters | OcrParameters
P = TypeVar("P", ChatParameters, OcrParameters)


def parameters_class(role: str | None) -> type[ChatParameters] | type[OcrParameters] | None:
    """The parameters a model of this role declares: a role-less model's may only be chat
    parameters, an embedding model has none."""
    if role == "embedding":
        return None
    return OcrParameters if role == "ocr" else ChatParameters


class ModelDefinition(BaseModel):
    """One model: the Provider that serves it, optionally what it is used for, and its Model
    Parameters (required for chat and OCR models, refused for embedding models)."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    role: ModelRole | None = None
    parameters: ModelParameters | None = None

    @model_validator(mode="before")
    @classmethod
    def parse_parameters(cls, data: Any) -> Any:
        """Validate `parameters` with the class of the model's role, not as a loose union."""
        if not isinstance(data, dict) or data.get("parameters") is None:
            return data
        raw = data["parameters"]
        if isinstance(raw, BaseModel):
            raw = raw.model_dump()
        kind = parameters_class(data.get("role"))
        if kind is None:
            raise ValueError("an embedding model takes no parameters")
        try:
            parameters = kind.model_validate(raw)
        except ValidationError as exc:
            raise ValueError(validation_message(exc, prefix="parameters")) from exc
        return data | {"parameters": parameters}


class LLMRegistryFileConfig(BaseModel):
    """The registry file: Providers, models and the three default models."""

    model_config = ConfigDict(extra="forbid")

    default_model: str
    default_embedding_model: str
    default_ocr_model: str | None = None
    providers: dict[str, ProviderDefinition] = Field(default_factory=dict)
    models: dict[str, ModelDefinition] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def refuse_legacy_format(cls, data: Any) -> Any:
        models = data.get("models") if isinstance(data, dict) else None
        if isinstance(models, dict) and any(
            isinstance(entry, dict) and "base_url" in entry for entry in models.values()
        ):
            raise ValueError(
                "this is the old registry format, where each model has its own base_url: "
                "move base_url and api_key into a `providers:` section and give each model a "
                "`provider:` name (see config/llm_models.yaml in the repository)"
            )
        return data

    @model_validator(mode="before")
    @classmethod
    def require_parameters(cls, data: Any) -> Any:
        """Every chat and OCR model declares all of its parameters, and a role-less model that
        declares any declares all of them; the code has no defaults."""
        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, dict):
            return data
        for name, entry in models.items():
            if not isinstance(entry, dict):
                continue
            role, parameters = entry.get("role"), entry.get("parameters")
            kind = parameters_class(role)
            if kind is None or isinstance(parameters, BaseModel):
                continue
            if role is None and parameters is None:
                continue  # usable for chat only once it declares chat parameters
            given = parameters.keys() if isinstance(parameters, dict) else ()
            missing = [key for key in kind.model_fields if key not in given]
            if missing:
                raise ValueError(
                    f"model '{name}' lacks the parameters {', '.join(missing)} "
                    f"(declare them under its `parameters:`)"
                )
        return data

    @model_validator(mode="after")
    def validate_references(self) -> LLMRegistryFileConfig:
        for name in self.providers:
            if not PROVIDER_NAME.match(name):
                raise ValueError(
                    f"Provider name '{name}' must be lower case letters, digits, '_' or '-'"
                )
        for model_name, model in self.models.items():
            if not model_name.strip():
                raise ValueError("a model name must not be empty")
            if model.provider not in self.providers:
                raise ValueError(
                    f"model '{model_name}' names the Provider '{model.provider}', "
                    "which is not registered"
                )
        for field, (label, role) in DEFAULT_LABELS.items():
            model_name = getattr(self, field)
            if model_name is None:
                continue
            model = self.models.get(model_name)
            if model is None:
                raise ValueError(f"the {label} '{model_name}' is not a registered model")
            if model.role is not None and model.role != role:
                raise ValueError(
                    f"the {label} '{model_name}' has the role {model.role}, not {role}"
                )
        return self

    def default_names(self) -> set[str]:
        return {
            name
            for name in (self.default_model, self.default_embedding_model, self.default_ocr_model)
            if name
        }

    def models_of(self, provider: str) -> list[str]:
        return [name for name, model in self.models.items() if model.provider == provider]

    def _parameters(self, model_name: str, kind: type[P], label: str) -> P:
        model = self.models.get(model_name)
        if model is None:
            raise ValueError(f"model '{model_name}' is not registered")
        if not isinstance(model.parameters, kind):
            raise ValueError(f"model '{model_name}' has no {label} parameters")
        return model.parameters

    def chat_parameters(self, model_name: str) -> ChatParameters:
        """Raises ValueError for an unregistered model or one without chat parameters."""
        return self._parameters(model_name, ChatParameters, "chat")

    def ocr_parameters(self, model_name: str) -> OcrParameters:
        """Raises ValueError for an unregistered model or one without OCR parameters."""
        return self._parameters(model_name, OcrParameters, "OCR")


class ApiKey(BaseModel):
    """A Provider's key as resolved, and where it came from. Only `describe` leaves the backend."""

    value: str = ""
    source: KeySource = "none"
    env_var: str | None = None

    def describe(self) -> dict[str, Any]:
        """What may be shown: the source and the last four characters, never the key."""
        masked = None
        if self.value:
            masked = f"…{self.value[-4:]}" if len(self.value) >= 12 else "set"
        return {"source": self.source, "env_var": self.env_var, "masked": masked}


def resolve_api_key(
    name: str,
    provider: ProviderDefinition,
    secrets: Mapping[str, str],
    environ: Mapping[str, str] | None = None,
) -> ApiKey:
    """The secrets file first, then the `${VAR}` the registry file names."""
    environ = os.environ if environ is None else environ
    env_var = provider.env_var
    secret = str(secrets.get(name) or "").strip()
    if secret:
        return ApiKey(value=secret, source="secrets", env_var=env_var)
    if env_var:
        value = str(environ.get(env_var) or "").strip()
        if value:
            return ApiKey(value=value, source="env", env_var=env_var)
    return ApiKey(env_var=env_var)


class OpenAIClientService(BaseModel):
    """The live Model Registry: OpenAI-compatible clients, built on first use per model.

    Keys are resolved when a client is built, so environment variables loaded after startup
    (the server loads .env in its lifespan) still count.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    registry_config: LLMRegistryFileConfig
    secrets: dict[str, str] = Field(default_factory=dict)
    chat_model: str = Field(default="")
    embedding_model: str = Field(default="")
    ocr_model: str = Field(default="")
    default_model: str = Field(default="")
    client_factory: ProviderClientFactory | None = None
    environ: Mapping[str, str] | None = None

    _clients: dict[str, Any] = PrivateAttr(default_factory=dict)

    @model_validator(mode="after")
    def apply_defaults(self) -> OpenAIClientService:
        config = self.registry_config
        self.default_model = self.default_model.strip() or config.default_model
        self.chat_model = self.chat_model.strip() or self.default_model
        self.embedding_model = self.embedding_model.strip() or config.default_embedding_model
        self.ocr_model = self.ocr_model.strip() or (config.default_ocr_model or "")
        return self

    @property
    def providers(self) -> dict[str, ProviderDefinition]:
        return self.registry_config.providers

    @property
    def models(self) -> dict[str, ModelDefinition]:
        return self.registry_config.models

    def chat_parameters(self, model_name: str) -> ChatParameters:
        return self.registry_config.chat_parameters(model_name)

    def ocr_parameters(self, model_name: str) -> OcrParameters:
        return self.registry_config.ocr_parameters(model_name)

    def api_key(self, provider: str) -> ApiKey:
        return resolve_api_key(provider, self.providers[provider], self.secrets, self.environ)

    def is_configured(self, provider: str) -> bool:
        """False when the Provider needs a key and has none."""
        definition = self.providers[provider]
        return not definition.requires_key or bool(self.api_key(provider).value)

    def _build_client(self, model_name: str) -> Any:
        """A client from the client factory as it comes, else one through infra.tracing:
        traced for chat and OCR models, never for embedding models, and without its own retries
        for models with chat parameters (a role-less one can be used for chat too)."""
        model = self.models[model_name]
        provider_name = model.provider
        provider = self.providers[provider_name]
        key = self.api_key(provider_name)
        if provider.requires_key and not key.value:
            where = f" or the environment variable {key.env_var}" if key.env_var else ""
            raise NotConfigured(
                f"Provider '{provider_name}' (for model '{model_name}') needs an API key: "
                f"set it on the Models page{where}"
            )
        base_url = normalize_base_url(provider.base_url)
        api_key = key.value or "not-needed"
        if self.client_factory is not None:
            return self.client_factory(base_url, api_key)
        from infra.tracing import openai_client

        return openai_client(
            base_url,
            api_key,
            traced=model.role != "embedding",
            client_retries=not isinstance(model.parameters, ChatParameters),
        )

    def get_client(self, model_name: str | None = None) -> Any:
        """The client for a registered model (the default chat model when none is named).

        Raises ValueError for an unknown model and NotConfigured when its Provider lacks a key.
        """
        selected = (model_name or "").strip() or self.default_model
        if selected not in self.models:
            raise ValueError(f"Unknown model: {selected}")
        client = self._clients.get(selected)
        if client is None:
            client = self._build_client(selected)
            self._clients[selected] = client
        return client
