"""Make and score the Figure Reference Set: how well `ocr_figures` reads figures.

Example (from darc-el-backend/):
    python src/figure_reference_cli.py sample    # once: the workbook and the images
    python src/figure_reference_cli.py images    # the images again, from the PDFs
    python src/figure_reference_cli.py score     # how well the figures marked as done were read
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent / "darc-el"
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

REPO_ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--source", default=str(REPO_ROOT / "data"), help="Folder with PDFs")
    common.add_argument(
        "--extracted", default=str(REPO_ROOT / "extracted"), help="Folder with the Renditions"
    )
    common.add_argument(
        "--workbook",
        default=str(REPO_ROOT / "config" / "figure_reference.xlsx"),
        help="The Figure Reference Set",
    )
    common.add_argument(
        "--out",
        default=str(REPO_ROOT / "extracted" / "figure_reference"),
        help="Folder for the figure images and the scored values",
    )
    parser = argparse.ArgumentParser(description="Make and score the Figure Reference Set")
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser(
        "sample", parents=[common], help="Draw the figures; write the workbook and the images"
    )
    sample.add_argument("--seed", type=int, default=1, help="Another seed draws other figures")
    commands.add_parser(
        "images", parents=[common], help="Make the images again for the figures of the workbook"
    )
    score_parser = commands.add_parser(
        "score", parents=[common], help="Compare ocr_figures with what the workbook records"
    )
    score_parser.add_argument(
        "--held-back",
        action="store_true",
        help="Score the held-back figures instead: once, when the reading is no longer changed",
    )
    return parser


def pdfs(args: argparse.Namespace) -> dict[str, Path]:
    """DOI -> PDF."""
    from corpus import document_pdfs
    from infra.doi import DOI_OVERRIDES_PATH_ENV, load_doi_overrides

    configured = os.getenv(DOI_OVERRIDES_PATH_ENV, "").strip()
    overrides = load_doi_overrides(configured or REPO_ROOT / "config" / "doi_overrides.yaml")
    return document_pdfs(Path(args.source), overrides)


def renditions(pdf_files: dict[str, Path], args: argparse.Namespace) -> dict[str, str]:
    """DOI -> `ocr_figures` text, for the Documents that have one."""
    from corpus import read_rendition, rendition_file
    from vocabulary import Rendition

    texts = {}
    for doi, pdf in pdf_files.items():
        path = rendition_file(Path(args.extracted), Rendition.OCR_FIGURES, pdf.stem)
        if file := read_rendition(path):
            texts[doi] = file.text
    return texts


def make_sample(args: argparse.Namespace) -> int:
    from figure_reference import SampleTooSmall, draw_sample, new_workbook
    from infra.files import write_atomically

    workbook = Path(args.workbook)
    if workbook.exists():
        print(f"{workbook} exists and may hold recorded values; it is kept.", file=sys.stderr)
        return 2
    pdf_files = pdfs(args)
    try:
        sample = draw_sample(renditions(pdf_files, args), args.seed)
    except SampleTooSmall as exc:
        print(exc, file=sys.stderr)
        return 2
    write_atomically(workbook, new_workbook(sample))
    print(f"Workbook: {workbook}")
    return make_images(args)


def make_images(args: argparse.Namespace) -> int:
    from figure_reference import read_sample, write_images

    folder = Path(args.out) / "images"
    problems = write_images(read_sample(Path(args.workbook)), pdfs(args), folder)
    print(f"Images: {folder}")
    for doi, problem in problems.items():
        print(f"{doi}: {problem}", file=sys.stderr)
    return 1 if problems else 0


def score(args: argparse.Namespace) -> int:
    from figure_reference import (
        SheetMistakes,
        estimated_line,
        read_recorded,
        read_sample,
        score_figures,
        scores_table,
        verdicts_workbook,
    )
    from infra.files import write_atomically

    workbook = Path(args.workbook)
    try:
        recorded = read_recorded(workbook)
    except SheetMistakes as exc:
        print(exc, file=sys.stderr)
        return 2
    sample = read_sample(workbook)
    chosen = [figure for figure in sample if figure.held_back == args.held_back]
    done = [figure for figure in recorded if figure.figure.held_back == args.held_back]
    if not done and recorded:
        count = f"{len(recorded)} done figure{' is' if len(recorded) == 1 else 's are'}"
        if args.held_back:
            print(f"{count} not held back, and none that is held back.", file=sys.stderr)
        else:
            print(f"{count} held back, and none that is not: see --held-back.", file=sys.stderr)
        return 2
    if not done:
        print(f"No figure is done: mark them in the Done column of {workbook}.", file=sys.stderr)
        return 2
    pdf_files = pdfs(args)
    scores = score_figures(done, renditions(pdf_files, args), pdf_files.keys())
    notes = [f"Not scored, {doi}: {problem}" for doi, problem in scores.problems.items()]
    for why, numbers in (
        ("the Rendition does not have them any more", scores.not_found),
        ("they could not be read by the OCR model", scores.failed),
    ):
        if numbers:
            notes.append(f"Figures not scored, because {why}: {', '.join(map(str, numbers))}")
    if not scores.figures:
        print("\n".join(notes), file=sys.stderr)
        return 2

    print(scores_table(scores))
    print()
    print(estimated_line(scores))
    print(f"Key Facts: {sum(len(figure.key_facts) for figure in scores.figures)}")
    if len(done) < len(chosen):
        print(f"{len(chosen) - len(done)} of the {len(chosen)} figures are not done.")
    for note in notes:
        print(note)
    if not args.held_back:
        print(f"{len(sample) - len(chosen)} held-back figures are left out (--held-back).")
    values = Path(args.out) / ("score_held_back.xlsx" if args.held_back else "score.xlsx")
    try:
        write_atomically(values, verdicts_workbook(scores))
    except OSError as exc:
        print(f"{values} could not be written; is it open in Excel? {exc}", file=sys.stderr)
        return 1
    print(f"Every value: {values}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command != "sample" and not Path(args.workbook).exists():
        print(f"{args.workbook} does not exist; `sample` makes it.", file=sys.stderr)
        return 2
    from figure_reference import WorkbookDamaged

    commands = {"sample": make_sample, "images": make_images, "score": score}
    try:
        return commands[args.command](args)
    except WorkbookDamaged as exc:
        print(exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
