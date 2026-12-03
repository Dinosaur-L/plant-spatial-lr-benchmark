"""Render the manuscript figures from the frozen Source Data tables."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd
from PIL import Image

import plot_coupling_control
import plot_fig5_maize
import plot_fig6_expression_input
import plot_masking_comparison
import plot_unmasked_comparison
from manuscript_revision.plot_supplementary_figures import generation_figure, sensitivity_figure


DATA = Path(__file__).resolve().parents[1] / "data"
WORKFLOW = DATA / "Fig1_R2_Study_Workflow.png"
IMPLEMENTATION_NAMES = {label: name for name, label in plot_unmasked_comparison.METHOD_LABELS.items()}
SIMULATION = (
    "Fig2_benchmark_replicates.csv", "Fig3_dropout_replicates.csv", "Fig4_coupling_replicates.csv",
)
TIFF_STEMS = (
    "Fig2_benchmark_ranking", "Fig3_dropout", "Fig4_spatial_coupling", "Fig5_maize_raw_counts",
    "Fig6_raw_vs_imputed", "FigS1_simulation_checks", "FigS2_maize_sensitivity",
)


def render(archive, output):
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temporary:
        frozen = Path(temporary)
        with ZipFile(archive) as data:
            for member in data.namelist():
                path = Path(member)
                if path.parent.as_posix() == "Source_data" and path.suffix == ".csv":
                    (frozen / path.name).write_bytes(data.read(member))
        for name in SIMULATION:
            path = frozen / name
            frame = pd.read_csv(path)
            frame["method"] = frame.method.replace(IMPLEMENTATION_NAMES)
            frame.to_csv(path, index=False)
        with Image.open(WORKFLOW) as artwork:
            artwork.convert("RGB").save(output / "Fig1_R2_Study_Workflow.tiff",
                                        dpi=(600, 600), compression="tiff_lzw")
        plot_unmasked_comparison.plot(frozen / SIMULATION[0], output)
        records, summary = plot_masking_comparison.read_summary(frozen / SIMULATION[1])
        plot_masking_comparison.draw(records, summary, output)
        plot_coupling_control.plot(frozen / SIMULATION[2], output)
        plot_fig5_maize.plot(output, frozen=frozen)
        plot_fig6_expression_input.draw(output, frozen=frozen)
        generation_figure(output, output, frozen=frozen)
        sensitivity_figure(output, output, frozen=frozen)
        for stem in TIFF_STEMS:
            target = output / f"{stem}.tiff"
            with Image.open(target) as image:
                rgb = image.convert("RGB")
            rgb.save(target, dpi=(600, 600), compression="tiff_lzw")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA / "Source_data.zip")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.source, args.output)
