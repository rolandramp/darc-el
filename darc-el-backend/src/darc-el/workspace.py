"""The Workspace: what one entry point (the server or the CLI) works with.

It holds the folders, the Ground Truth, the DOI overrides, the Chunk versions, the models, the
stores and the Prompt Set repository, and builds every service from them. The server builds it from environment
variables (`Workspace.from_env`), the CLI from its arguments; tests build it with in-memory stores and fake models. Whatever the
Workspace opens it also closes: use it as a context manager, or call `close`.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from analysis import (
    SEED_ZIP,
    AnalysisRun,
    AnalysisRunService,
    AnalysisStore,
    InMemoryAnalysisStore,
    MethodBuilder,
    PromptSetRepository,
    PromptTrialService,
    PropertyAsker,
    RetrievalCheck,
    RetrievalOption,
    excluded_dois,
    prompted_findings,
    read_seed,
    versions_used,
)
from benchmark import BenchmarkService
from corpus import (
    EXTRACTION_OUTPUT_ROOT_ENV,
    EXTRACTION_SOURCE_ROOT_ENV,
    CorpusService,
    RenditionStore,
    document_pdfs,
)
from ground_truth import (
    GroundTruth,
    GroundTruthStore,
    InMemoryGroundTruthStore,
    load_ground_truth,
)
from indexing import (
    ChunkSet,
    ChunkStore,
    ChunkVersions,
    InMemoryChunkStore,
    RenditionIndexService,
    load_chunk_versions,
    resolve_chunk_versions_path,
)
from infra.doi import load_doi_overrides, resolve_doi_overrides_path
from infra.errors import NotConfigured, NotFound, ServiceUnavailable, Unavailable
from pipeline import Pipeline
from pydantic import ValidationError
from text_extraction import ExtractionMethod, MarkdownExtractionService, TextExtractionOutcomes
from vocabulary import Property

if TYPE_CHECKING:
    from infra.neo4j import Neo4jConnection

DEFAULT_EXTRACTION_SOURCE_ROOT = "/app/data"
DEFAULT_EXTRACTION_OUTPUT_ROOT = "/app/extracted"


def root_from_env(env: str, default: str) -> Path:
    return Path(os.getenv(env, "").strip() or default).resolve()


# -- Models ---------------------------------------------------------------------------------------


class Models(Protocol):
    """The chat, embedding and OCR models. `embedder` and `ocr` raise ValueError when unconfigured."""

    def asker(self, model: str | None) -> PropertyAsker: ...

    def embedder(self) -> Any: ...

    def ocr(self) -> Any: ...


class LlmModels:
    """Models from the LLM registry, each optionally served from a URL given directly instead.

    The Model Parameters always come from the registry, also for a model served from a URL: its
    entry is the one of the model recorded (the named chat model or the default chat model, the
    default OCR model). `registry` is only called when a model is needed; the CLI's registry
    file is then read once.
    """

    def __init__(
        self,
        registry: Callable[[], Any],
        *,
        chat_url: str | None = None,
        embed_url: str | None = None,
        ocr_url: str | None = None,
    ) -> None:
        self._registry_factory = registry
        self._registry: Any | None = None
        self.chat_url = chat_url
        self.embed_url = embed_url
        self.ocr_url = ocr_url
        self._chat_client: Any | None = None

    def registry(self) -> Any:
        if self._registry is None:
            self._registry = self._registry_factory()
        return self._registry

    def asker(self, model: str | None) -> PropertyAsker:
        """Raises ValueError for an unregistered model or one without chat parameters."""
        llm = self.registry()
        name = model or llm.default_model
        parameters = llm.chat_parameters(name)
        if self.chat_url:
            if self._chat_client is None:
                self._chat_client = _url_client(self.chat_url, traced=True, client_retries=False)
            # llama.cpp serves one model and ignores the name; record what was asked for.
            client = self._chat_client
        else:
            client = llm.get_client(model_name=name)
        return PropertyAsker(
            client,
            name,
            temperature=parameters.temperature,
            max_tokens=parameters.max_tokens,
            use_json_schema=parameters.use_json_schema,
            top_p=parameters.top_p,
            reasoning_effort=parameters.reasoning_effort,
            seed=parameters.seed,
            presence_penalty=parameters.presence_penalty,
            top_k=parameters.top_k,
            request_timeout=parameters.request_timeout,
        )

    def embedder(self) -> Any:
        from indexing import EmbeddingService

        if self.embed_url:
            return EmbeddingService(
                client=_url_client(self.embed_url, traced=False),
                model_name=self.registry().embedding_model,
            )
        return EmbeddingService(llm_client_service=self.registry())

    def ocr(self) -> Any:
        """NotConfigured without a default OCR model, ValueError when it has no OCR parameters."""
        from text_extraction import OcrService

        llm = self.registry()
        name = llm.ocr_model
        if not name:
            raise NotConfigured("the registry has no default OCR model")
        parameters = llm.ocr_parameters(name)
        source: dict[str, Any] = (
            {"client": _url_client(self.ocr_url, traced=True)}
            if self.ocr_url
            else {"llm_client_service": llm}
        )
        return OcrService(
            model_name=name,
            temperature=parameters.temperature,
            max_tokens=parameters.max_tokens,
            request_timeout=parameters.request_timeout,
            **source,
        )


def _url_client(url: str, *, traced: bool, client_retries: bool = True) -> Any:
    """A client for a CLI URL override: traced for chat and OCR, never for embeddings, and
    without its own retries for chat."""
    from infra.llm import normalize_base_url
    from infra.tracing import openai_client

    return openai_client(
        normalize_base_url(url), "not-needed", traced=traced, client_retries=client_retries
    )


# -- Storage --------------------------------------------------------------------------------------


class Storage(Protocol):
    """Where Analysis Runs, Property Findings, Chunks, the Ground Truth and the Prompt Sets are
    kept."""

    def analysis_store(self) -> AnalysisStore: ...

    def chunk_store(self) -> ChunkStore: ...

    def ground_truth_store(self) -> GroundTruthStore: ...

    def prompt_set_repository(self) -> PromptSetRepository:
        """NotConfigured when this storage keeps no Prompt Sets."""
        ...


class Neo4jStorage:
    """Neo4j. `connection` builds the connection (default: from the environment); it
    raises ValueError without a password. `prompt_seed_zip` is the History Zip the
    Prompt Set repository seeds a Property without a version from (default: the image's,
    `analysis.SEED_ZIP`); None turns seeding off."""

    def __init__(
        self,
        connection: Callable[[], Neo4jConnection] | None = None,
        *,
        prompt_seed_zip: Path | None = SEED_ZIP,
    ) -> None:
        self._connection = connection
        self._prompt_seed_zip = prompt_seed_zip

    def _connect(self) -> Neo4jConnection:
        from infra.neo4j import Neo4jConnection

        try:
            if self._connection is not None:
                return self._connection()
            return Neo4jConnection()
        except ValidationError as exc:  # no password: Neo4j is not set up for this server
            messages = [error["msg"].removeprefix("Value error, ") for error in exc.errors()]
            raise NotConfigured("; ".join(messages)) from exc

    def analysis_store(self) -> AnalysisStore:
        from analysis import Neo4jAnalysisStore

        return Neo4jAnalysisStore(self._connect())

    def chunk_store(self) -> ChunkStore:
        from indexing import Neo4jChunkStore

        return Neo4jChunkStore(self._connect())

    def ground_truth_store(self) -> GroundTruthStore:
        from ground_truth import Neo4jGroundTruthStore

        return Neo4jGroundTruthStore(self._connect())

    def prompt_set_repository(self) -> PromptSetRepository:
        from analysis import Neo4jPromptSetRepository

        return Neo4jPromptSetRepository(self._connect(), seed_zip=self._prompt_seed_zip)


class MemoryStorage:
    """In memory: nothing outlives the process. Pass stores to share them between Workspaces.

    Prompt Sets are not kept in memory: `prompt_sets` builds the repository they are read from
    (for the CLI's --no-store, Neo4j's); without it, asking for them is NotConfigured."""

    def __init__(
        self,
        analysis: AnalysisStore | None = None,
        chunks: ChunkStore | None = None,
        prompt_sets: Callable[[], PromptSetRepository] | None = None,
        *,
        ground_truth: GroundTruthStore | None = None,
    ) -> None:
        self._analysis = analysis if analysis is not None else InMemoryAnalysisStore()
        self._chunks = chunks if chunks is not None else InMemoryChunkStore()
        self._ground_truth = (
            ground_truth if ground_truth is not None else InMemoryGroundTruthStore()
        )
        self._prompt_sets = prompt_sets

    def analysis_store(self) -> AnalysisStore:
        return self._analysis

    def chunk_store(self) -> ChunkStore:
        return self._chunks

    def ground_truth_store(self) -> GroundTruthStore:
        return self._ground_truth

    def prompt_set_repository(self) -> PromptSetRepository:
        if self._prompt_sets is None:
            raise NotConfigured("this Workspace keeps no Prompt Sets")
        return self._prompt_sets()


# -- Workspace ------------------------------------------------------------------------------------

_UNSET: Any = object()


class Workspace:
    """`ground_truth` is "stored" for what `storage` keeps (the server), the path of a workbook
    (the CLI), a Ground Truth as it is, or None for none, which never asks the storage.

    `prompt_sets` is a Prompt Set repository to borrow: the Workspace uses it and leaves it
    open. None (the default) builds one from `storage` on first use, which the Workspace owns
    and closes."""

    def __init__(
        self,
        *,
        source_root: Path,
        extracted_root: Path,
        ground_truth: GroundTruth | Path | Literal["stored"] | None,
        doi_overrides: dict[str, str] | Path,
        chunk_versions: ChunkVersions | Path,
        models: Models,
        storage: Storage,
        prompt_sets: PromptSetRepository | None = None,
    ) -> None:
        self.source_root = Path(source_root)
        self.extracted_root = Path(extracted_root)
        self.borrowed_prompt_sets = prompt_sets
        self.ground_truth_source = ground_truth
        self.doi_overrides_source = doi_overrides
        self.chunk_versions_source = chunk_versions
        self.models = models
        self.storage = storage
        self._ground_truth = _UNSET
        self._doi_overrides = None
        self._chunk_versions = None
        self._renditions = None
        self._analysis_store = None
        self._chunk_store = None
        self._ground_truth_store = None
        self._owned_prompt_sets = None

    @classmethod
    def from_env(cls, llm_client_service: Any) -> Workspace:
        """The server's Workspace: folders and files from environment variables, models from the
        shared LLM registry, Findings, Chunks, the Ground Truth and Prompt Sets in Neo4j."""
        return cls(
            source_root=root_from_env(EXTRACTION_SOURCE_ROOT_ENV, DEFAULT_EXTRACTION_SOURCE_ROOT),
            extracted_root=root_from_env(
                EXTRACTION_OUTPUT_ROOT_ENV, DEFAULT_EXTRACTION_OUTPUT_ROOT
            ),
            ground_truth="stored",
            doi_overrides=resolve_doi_overrides_path(),
            chunk_versions=resolve_chunk_versions_path(),
            models=LlmModels(lambda: llm_client_service),
            storage=Neo4jStorage(),
        )

    def replace(self, **changes: Any) -> Workspace:
        """A fresh Workspace with some inputs changed; it shares nothing that this one opened."""
        inputs = {
            "source_root": self.source_root,
            "extracted_root": self.extracted_root,
            "ground_truth": self.ground_truth_source,
            "doi_overrides": self.doi_overrides_source,
            "chunk_versions": self.chunk_versions_source,
            "models": self.models,
            "storage": self.storage,
            "prompt_sets": self.borrowed_prompt_sets,
        }
        return Workspace(**(inputs | changes))

    # -- inputs

    @property
    def ground_truth(self) -> GroundTruth | None:
        """Read once, on first use; None when there is none. A store or workbook that cannot be
        read raises here every time: as None, it would make a run without a scope cover the
        whole Corpus."""
        if self._ground_truth is _UNSET:
            source = self.ground_truth_source
            if source == "stored":
                source = self._stored_ground_truth()
            elif isinstance(source, Path):
                source = load_ground_truth(source) if source.exists() else None
            self._ground_truth = source
        return self._ground_truth

    def _stored_ground_truth(self) -> GroundTruth | None:
        documents = {
            stored.doi: stored.ground_truth for stored in self.ground_truth_store().read_all()
        }
        return GroundTruth(source="Neo4j", documents=documents) if documents else None

    @property
    def doi_overrides(self) -> dict[str, str]:
        if self._doi_overrides is None:
            source = self.doi_overrides_source
            self._doi_overrides = (
                load_doi_overrides(source) if isinstance(source, Path) else dict(source)
            )
        return self._doi_overrides

    @property
    def chunk_versions(self) -> ChunkVersions:
        """Read on first use. ValueError for a missing or invalid file."""
        if self._chunk_versions is None:
            source = self.chunk_versions_source
            self._chunk_versions = (
                load_chunk_versions(source) if isinstance(source, Path) else source
            )
        return self._chunk_versions

    def ground_truth_dois(self) -> set[str]:
        """The Documents with Ground Truth, for the Document list; none when there is none or it
        can't be read, so an unreachable Neo4j or an unreadable workbook doesn't hide the
        Documents."""
        try:
            truth = self.ground_truth
        except Exception:
            return set()
        return set(truth.dois()) if truth else set()

    def few_shot_dois(self, runs: Iterable[AnalysisRun] = ()) -> set[str]:
        """Documents used as few-shot examples in the latest Prompt Set Versions or in one that
        any of the runs used. A Benchmark of these runs leaves them out, their exports flag them."""
        repository = self.prompt_set_repository()
        versions = [*repository.list_latest(), *versions_used(repository, runs)]
        return excluded_dois(version.prompt_set for version in versions)

    # -- Documents and text

    def corpus(self) -> CorpusService:
        return CorpusService(
            source_root=self.source_root,
            extracted_root=self.extracted_root,
            doi_overrides=self.doi_overrides,
            ground_truth_dois=self.ground_truth_dois,
            outcomes=self.text_extraction_outcomes(),
            chunk_records=self.chunk_store,
            default_chunk_set_id=self.default_chunk_set_id,
        )

    def renditions(self) -> RenditionStore:
        if self._renditions is None:
            self._renditions = RenditionStore(
                root=self.extracted_root, doi_overrides=self.doi_overrides
            )
        return self._renditions

    def text_extraction_outcomes(self) -> TextExtractionOutcomes:
        return TextExtractionOutcomes(self.extracted_root)

    def text_extraction_service(
        self,
        methods: list[ExtractionMethod],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        request_timeout: float | None = None,
    ) -> MarkdownExtractionService:
        """The OCR service, built only for `ocr` and `ocr_figures`, takes the overrides given; the rest stay the
        OCR model's registry values."""
        ocr = (
            self.models.ocr().with_overrides(
                temperature=temperature, max_tokens=max_tokens, request_timeout=request_timeout
            )
            if any(method.uses_ocr_model for method in methods)
            else None
        )
        return MarkdownExtractionService(ocr_service=ocr)

    # -- stores

    def analysis_store(self) -> AnalysisStore:
        if self._analysis_store is None:
            self._analysis_store = self.storage.analysis_store()
        return self._analysis_store

    def chunk_store(self) -> ChunkStore:
        if self._chunk_store is None:
            self._chunk_store = self.storage.chunk_store()
        return self._chunk_store

    def ground_truth_store(self) -> GroundTruthStore:
        """Where Ground Truth is imported to and deleted from, whatever this Workspace's own
        `ground_truth` is."""
        if self._ground_truth_store is None:
            self._ground_truth_store = self.storage.ground_truth_store()
        return self._ground_truth_store

    def default_chunk_set_id(self) -> str:
        """The id of the default Chunk version's set with the current embedding model.
        ValueError when either is not configured."""
        embedding_model = self.models.embedder().model_name
        return ChunkSet(version=self.chunk_versions.get(), embedding_model=embedding_model).id

    def prompt_set_repository(self) -> PromptSetRepository:
        if self.borrowed_prompt_sets is not None:
            return self.borrowed_prompt_sets
        if self._owned_prompt_sets is None:
            self._owned_prompt_sets = self.storage.prompt_set_repository()
        return self._owned_prompt_sets

    # -- Analysis

    def methods(self, retrieval: bool | None = None) -> MethodBuilder:
        """The Analysis Methods. Retrieval needs the embedding model, the chunk store and the
        Chunk versions, of which each request picks one:
        with `retrieval=None` it is left out when they are not configured, with True their
        error is raised, with False they are not set up at all."""
        if retrieval is False:
            return MethodBuilder(self.renditions())
        try:
            embedder, chunks, versions = self._retrieval_inputs()
        except NotConfigured as exc:
            if retrieval:
                raise
            return MethodBuilder(self.renditions(), missing=str(exc))
        return MethodBuilder(self.renditions(), embedder, chunks, versions)

    def _retrieval_inputs(self) -> tuple[Any, ChunkStore, ChunkVersions]:
        """The embedding model, the chunk store and the Chunk versions. NotConfigured when one
        is not set up."""
        try:
            return self.models.embedder(), self.chunk_store(), self.chunk_versions
        except ValueError as exc:
            raise NotConfigured(str(exc)) from exc

    def indexer(self, chunking: str | None = None) -> RenditionIndexService:
        """Indexing's indexer of the Chunk version named (default: the file's default).
        ValueError for an unknown name, NotConfigured without an embedding model, a chunk store
        or the Chunk versions."""
        embedder, chunks, versions = self._retrieval_inputs()
        return RenditionIndexService(self.renditions(), embedder, chunks, versions.get(chunking))

    def prompt_trial_service(self, retrieval: bool | None = None) -> PromptTrialService:
        return PromptTrialService(
            store=self.renditions(),
            prompt_sets=self.prompt_set_repository(),
            asker_factory=self.models.asker,
            ground_truth=self.ground_truth,
            methods=self.methods(retrieval),
        )

    def analysis_run_service(self, retrieval: bool | None = None) -> AnalysisRunService:
        return AnalysisRunService(
            renditions=self.renditions(),
            prompt_sets=self.prompt_set_repository(),
            asker_factory=self.models.asker,
            store=self.analysis_store(),
            ground_truth=self.ground_truth,
            methods=self.methods(retrieval),
        )

    def retrieval_check(
        self,
        prompt_seed_zip: Path = SEED_ZIP,
        chunking: str | None = None,
        option: RetrievalOption | None = None,
    ) -> RetrievalCheck:
        """The retrieval check of the Chunk version named (default: the file's default), with an
        option on top if one is given, and the stored Prompt Sets and Prompted Findings. Without
        Neo4j it has no Findings; a Property without a stored Prompt Set takes its
        latest version in the seed zip."""
        from neo4j.exceptions import DriverError, Neo4jError

        version = self.chunk_versions.get(chunking)
        without_neo4j = None
        try:
            stored = self.prompt_set_repository().list_latest()
            findings = prompted_findings(self.analysis_store())
        except (NotConfigured, ServiceUnavailable, Unavailable, DriverError, Neo4jError) as exc:
            stored, findings, without_neo4j = [], [], str(exc)
        prompt_sets = {version.property: version for version in stored}
        missing = [prop for prop in Property if prop not in prompt_sets]
        history = read_seed(prompt_seed_zip, missing)
        seeds = {prop: versions[-1] for prop, versions in history.items()}
        return RetrievalCheck(
            self.renditions(),
            self.models.embedder(),
            self.ground_truth,
            prompt_sets | seeds,
            version,
            findings=findings,
            pdfs=document_pdfs(self.source_root, self.doi_overrides),
            without_neo4j=without_neo4j,
            seeded=seeds.keys(),
            option=option,
        )

    def benchmark_service(self) -> BenchmarkService:
        truth = self.ground_truth
        if truth is None:
            raise NotFound("There is no Ground Truth to score against: import a file first")
        flags = self.renditions().possibly_incomplete()
        return BenchmarkService(
            self.analysis_store(),
            truth,
            self.few_shot_dois,
            possibly_incomplete={doi for doi, incomplete in flags.items() if incomplete},
        )

    def pipeline(self, retrieval: bool | None = None) -> Pipeline:
        """The Pipeline, with the slices that do its stages."""
        return Pipeline(
            corpus=self.corpus(),
            ground_truth=self.ground_truth,
            text_extraction=self.text_extraction_service,
            indexer=self.indexer,
            analysis_runs=self.analysis_run_service(retrieval),
            benchmark=self.benchmark_service,
        )

    # -- lifetime

    def close(self) -> None:
        """Close the stores this Workspace opened, not a borrowed Prompt Set repository. Safe to
        call more than once."""
        for name in (
            "_analysis_store",
            "_chunk_store",
            "_ground_truth_store",
            "_owned_prompt_sets",
        ):
            store = getattr(self, name)
            setattr(self, name, None)
            close = getattr(store, "close", None)
            if close:
                close()

    def __enter__(self) -> Workspace:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
