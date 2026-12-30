"""The import rules are checked by walking every module's imports with `ast`."""

from __future__ import annotations

import ast
import unittest
from collections.abc import Collection
from pathlib import Path

from tests.paths import BACKEND_ROOT

PACKAGE_ROOT = BACKEND_ROOT / "src" / "darc-el"
SRC_ROOT = PACKAGE_ROOT.parent


def _project_names() -> frozenset[str]:
    """Top-level names that belong to the project: the packages and modules under
    src/darc-el, and the entry points next to it."""
    names = {p.stem for p in SRC_ROOT.glob("*.py")}
    names |= {p.stem for p in PACKAGE_ROOT.glob("*.py") if p.stem != "__init__"}
    names |= {p.name for p in PACKAGE_ROOT.iterdir() if (p / "__init__.py").exists()}
    return frozenset(names)


PROJECT = _project_names()

# One package per concept, whether or not it exists yet.
SLICES = frozenset(
    {
        "corpus",
        "text_extraction",
        "indexing",
        "analysis",
        "ground_truth",
        "benchmark",
        "corpus_analysis",
        "pipeline",
        "service_health",
        "figure_reference",
    }
)

# Which slices each slice may import: one direction only, Corpus at the bottom.
BELOW: dict[str, frozenset[str]] = {
    "corpus": frozenset(),
    "text_extraction": frozenset({"corpus"}),
    "indexing": frozenset({"corpus"}),
    "ground_truth": frozenset(),
    "analysis": frozenset({"corpus", "indexing", "ground_truth"}),
    "benchmark": frozenset({"analysis", "ground_truth"}),
    "corpus_analysis": frozenset({"analysis", "corpus"}),
    "pipeline": frozenset(
        {"corpus", "ground_truth", "text_extraction", "indexing", "analysis", "benchmark"}
    ),
    "service_health": frozenset(),
    "figure_reference": frozenset({"corpus", "text_extraction"}),
}
assert set(BELOW) == SLICES


# What uses the slices: the Workspace and the entry points.
ABOVE = frozenset({"workspace"} | {path.stem for path in SRC_ROOT.glob("*.py")})

KNOWN = SLICES | {"infra", "vocabulary", "workspace"}


def _top(module: str) -> str:
    return module.partition(".")[0]


def imports_in(
    source: str, module: str, *, is_package: bool, modules: Collection[str] = ()
) -> set[str]:
    """The modules that `source`, the code of `module`, imports, with relative imports
    resolved. `from x import y` counts as importing `x`, and also `x.y` when that is one of
    `modules`, so a submodule can't be reached around a package's `__init__`."""
    package = module if is_package else module.rpartition(".")[0]
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".") if package else []
                base = ".".join(parts[: len(parts) - node.level + 1])
                source_module = ".".join(p for p in (base, node.module) if p)
            else:
                source_module = node.module or ""
            found.add(source_module)
            found.update(
                f"{source_module}.{alias.name}"
                for alias in node.names
                if f"{source_module}.{alias.name}" in modules
            )
    return found


def project_imports() -> dict[str, set[str]]:
    """Every module under src/darc-el and what it imports."""
    sources: dict[str, tuple[Path, bool]] = {}
    for path in PACKAGE_ROOT.rglob("*.py"):
        parts = path.relative_to(PACKAGE_ROOT).with_suffix("").parts
        is_package = parts[-1] == "__init__"
        module = ".".join(parts[:-1] if is_package else parts)
        if module:  # src/darc-el/__init__.py belongs to no package
            sources[module] = (path, is_package)
    return {
        module: imports_in(
            path.read_text(encoding="utf-8"), module, is_package=is_package, modules=sources
        )
        for module, (path, is_package) in sources.items()
    }


def entry_point_imports() -> dict[str, set[str]]:
    """The entry points next to src/darc-el and what they import, inside functions too."""
    modules = project_imports().keys()
    return {
        path.stem: imports_in(
            path.read_text(encoding="utf-8"), path.stem, is_package=False, modules=modules
        )
        for path in SRC_ROOT.glob("*.py")
    }


def violations(modules: dict[str, set[str]]) -> list[str]:
    """Every broken rule, given each module's dotted name and the modules it imports."""
    found: list[str] = []
    for module, imported in sorted(modules.items()):
        own = _top(module)
        for name in sorted(imported):
            other = _top(name)
            if own == "vocabulary" and other in PROJECT | SLICES and other != own:
                found.append(
                    f"{module}: vocabulary imports {name}; it may import nothing from the project"
                )
            if own == "infra" and other in SLICES:
                found.append(f"{module}: infra imports {name}; it may import no slice")
            if own in SLICES and other in SLICES and other != own and name != other:
                found.append(f"{module} imports {name}; import slice {other} through its __init__")
            if own in SLICES and other in SLICES and other != own and other not in BELOW[own]:
                allowed = " and ".join(sorted(BELOW[own]))
                rule = f"may import only {allowed}" if allowed else "may import no slice"
                found.append(f"{module} imports {name}; {own} {rule}")
            # The server also reaches each slice's routes, which are not part of its __init__.
            routes = own == "main" and name == f"{other}.routes"
            if own in ABOVE and other in SLICES and name != other and not routes:
                found.append(f"{module} imports {name}; import slice {other} through its __init__")
            if own in SLICES and other == "workspace":
                found.append(f"{module} imports workspace; no slice may import the Workspace")
    return found


class ImportRuleTests(unittest.TestCase):
    def test_vocabulary_may_not_import_from_the_project(self) -> None:
        found = violations({"vocabulary": {"enum", "infra.errors"}})
        self.assertEqual(len(found), 1)
        self.assertIn("vocabulary imports infra.errors", found[0])

    def test_infra_may_not_import_a_slice(self) -> None:
        found = violations({"infra.llm": {"pydantic", "vocabulary", "corpus"}})
        self.assertEqual(len(found), 1)
        self.assertIn("infra.llm: infra imports corpus", found[0])

    def test_a_slice_imports_another_slice_only_through_its_init(self) -> None:
        found = violations(
            {
                "indexing.store": {"corpus", "corpus.renditions", "indexing.chunks", "infra.doi"},
            }
        )
        self.assertEqual(len(found), 1)
        self.assertIn("indexing.store imports corpus.renditions", found[0])

    def test_the_workspace_and_entry_points_import_slices_through_their_init(self) -> None:
        found = violations(
            {
                "analyze_cli": {"analysis", "analysis.history_zip"},
                "main": {"analysis.routes"},
                "workspace": {"analysis.prompt_store", "corpus"},
            }
        )
        self.assertEqual(len(found), 2)
        self.assertIn("analyze_cli imports analysis.history_zip", found[0])
        self.assertIn("workspace imports analysis.prompt_store", found[1])

    def test_a_slice_imports_only_the_slices_below_it(self) -> None:
        found = violations(
            {
                "corpus.documents": {"text_extraction", "infra.doi"},
                "text_extraction.operation": {"corpus"},
                "indexing.store": {"analysis"},
            }
        )
        self.assertEqual(len(found), 2)
        self.assertIn(
            "corpus.documents imports text_extraction; corpus may import no slice", found[0]
        )
        self.assertIn("indexing.store imports analysis; indexing may import only corpus", found[1])

    def test_no_slice_imports_the_workspace(self) -> None:
        found = violations({"pipeline.operation": {"workspace"}, "main": {"workspace"}})
        self.assertEqual(len(found), 1)
        self.assertIn("pipeline.operation imports workspace", found[0])

    def test_only_infra_tracing_imports_langfuse(self) -> None:
        importers = sorted(
            module
            for module, imported in project_imports().items()
            if any(_top(name) == "langfuse" for name in imported)
        )
        self.assertEqual(importers, ["infra.tracing"])

    def test_imports_are_read_from_the_source_including_relative_ones(self) -> None:
        source = "import os\nfrom . import chunks\nfrom ..corpus import Document\n"
        self.assertEqual(
            imports_in(source, "indexing.store", is_package=False),
            {"os", "indexing", "corpus"},
        )

    def test_importing_a_submodule_by_name_counts_as_importing_it(self) -> None:
        source = "from corpus import Document, renditions\n"
        self.assertEqual(
            imports_in(source, "indexing.store", is_package=False, modules={"corpus.renditions"}),
            {"corpus", "corpus.renditions"},
        )

    def test_the_backend_keeps_the_import_rules(self) -> None:
        self.assertEqual(violations(project_imports() | entry_point_imports()), [])

    def test_the_slices_that_exist_are_walked(self) -> None:
        walked = {_top(module) for module in project_imports()} & SLICES
        self.assertLessEqual(
            {
                "corpus",
                "text_extraction",
                "indexing",
                "analysis",
                "ground_truth",
                "benchmark",
                "corpus_analysis",
                "pipeline",
                "service_health",
                "figure_reference",
            },
            walked,
        )

    def test_every_top_level_package_is_a_slice_or_known(self) -> None:
        unknown = {_top(module) for module in project_imports()} - KNOWN
        self.assertEqual(unknown, set())


if __name__ == "__main__":
    unittest.main()
