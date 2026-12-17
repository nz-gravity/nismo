"""Plot the 6 November DE/rwalk BBH campaign from the published CSV."""

import argparse
import csv
import json
import math
from itertools import cycle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--results", type=Path, default=Path("main_results.csv"))
parser.add_argument("--output", type=Path)
parser.add_argument(
    "--morphz",
    type=Path,
    help="CSV with Dynesty-trained MorphZ and matched Dynesty evidence",
)
parser.add_argument(
    "--reference-live-points", type=int, choices=(2000, 4000), default=2000
)
parser.add_argument(
    "--campaign-only", action="store_true", help="Plot only Dynesty 100 and NIS"
)
parser.add_argument(
    "--absolute", action="store_true", help="Plot absolute log-evidence differences"
)
parser.add_argument(
    "--rerun-summary",
    type=Path,
    action="append",
    default=[],
    help="Summary CSV of an NIS rerun to overlay, repeatable",
)
args = parser.parse_args()
if args.reference_live_points == 4000 and args.morphz is None:
    parser.error(
        "the 4000-live-point reference requires --morphz with the matched evidence CSV"
    )

with args.results.open(newline="", encoding="utf-8") as stream:
    rows = sorted(csv.DictReader(stream), key=lambda row: int(row["event_id"]))

events = np.array([int(row["event_id"]) for row in rows])
assert np.array_equal(events, np.arange(100))
assert all(row["nis_status"] == "converged" for row in rows)

dynesty2000 = np.array([float(row["lnz_reference"]) for row in rows])
dynesty2000_error = np.array([float(row["lnz_reference_error"]) for row in rows])
reference = dynesty2000
reference_error = dynesty2000_error
morphz_rows = {}
if args.morphz:
    with args.morphz.open(newline="", encoding="utf-8") as stream:
        morphz_rows = {int(row["seed"]): row for row in csv.DictReader(stream)}
    for event in morphz_rows.keys() & set(events):
        row = morphz_rows[event]
        assert math.isclose(
            float(row["lnz_dynesty2000"]), dynesty2000[event], rel_tol=0, abs_tol=1e-8
        ), event
        assert math.isclose(
            float(row["lnz_err_dynesty2000"]),
            dynesty2000_error[event],
            rel_tol=0,
            abs_tol=1e-8,
        ), event
if args.reference_live_points == 4000:
    reference = np.array(
        [float(morphz_rows[event]["lnz_dynesty4000"]) for event in events]
    )
    reference_error = np.array(
        [float(morphz_rows[event]["lnz_err_dynesty4000"]) for event in events]
    )

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.linewidth": 0.55,
        "pdf.fonttype": 42,
    }
)
fig = plt.figure(figsize=(4.33, 10.24), dpi=400)
grid = fig.add_gridspec(
    2, 1, height_ratios=[1, 8], left=0.109, right=0.975, bottom=0.05, top=0.99, hspace=0
)
hist = fig.add_subplot(grid[0])
ax = fig.add_subplot(grid[1], sharex=hist)
for panel in (hist, ax):
    panel.set_axisbelow(True)
    panel.grid(axis="x", linestyle="--", linewidth=0.55, color=".9")
    panel.tick_params(length=2, width=0.5, direction="in", pad=2.5)
    panel.set_xlim(0 if args.absolute else -2.2, 4.1)
    panel.set_xticks(np.arange(0 if args.absolute else -2, 5))
hist.tick_params(labelbottom=False, bottom=False)
hist.set_yticks([])
hist.spines["bottom"].set_visible(False)
ax.spines["top"].set_visible(False)
ax.axhline(100, color=".72", lw=0.65, linestyle=(0, (1, 3)), clip_on=False)
ax.axvline(0, color=".55", lw=0.5)
ax.set_ylim(-1, 100)
ax.set_yticks(np.arange(0, 100, 5))
ax.grid(axis="y", color=".96", linewidth=0.35)
ax.set_ylabel("Event ID")
difference_label = (
    rf"\log \widehat{{z}} - \log z_{{\mathrm{{Dynesty}},{args.reference_live_points}}}"
)
if args.absolute:
    difference_label = rf"\left|{difference_label}\right|"
ax.set_xlabel(f"${difference_label}$")
bins = np.arange(0, 4.2, 0.18) if args.absolute else np.arange(-2, 4.01, 0.18)
series = []
for method, label, color in [
    ("cheap", "Dynesty 100", "black"),
    ("nismo", "NIS", "#ce252b"),
]:
    # The published CSV stores each method's estimate minus the matched
    # 2,000-live-point Dynesty estimate, including for the 100-live-point run.
    field = f"delta_lnz_{method}_reference"
    values = np.array([float(row[field]) for row in rows])
    errors = np.array([float(row[field + "_error"]) for row in rows])
    if args.reference_live_points == 4000:
        values += dynesty2000 - reference
        # Replace the old reference contribution in the reported quadrature error.
        method_variance = errors**2 - dynesty2000_error**2
        assert np.all(method_variance >= 0)
        errors = np.sqrt(method_variance + reference_error**2)
    series.append(
        (label, color, "o", events, values, errors, 1.65 if method == "cheap" else 0)
    )

if args.reference_live_points == 4000 and not args.campaign_only:
    series.append(
        (
            "Dynesty 2000",
            "#007f84",
            "s",
            events,
            dynesty2000 - reference,
            np.hypot(dynesty2000_error, reference_error),
            1.3,
        )
    )

show_morphz = args.morphz is not None and not args.campaign_only
if show_morphz:
    morphz_points = []
    for event in events:
        morphz = morphz_rows.get(event)
        if (
            morphz is None
            or not morphz["lnz_morph_dynesty"]
            or not morphz["lnz_err_morph_dynesty"]
        ):
            continue
        morphz_points.append(
            (
                event,
                float(morphz["lnz_morph_dynesty"]) - reference[event],
                math.hypot(
                    float(morphz["lnz_err_morph_dynesty"]), reference_error[event]
                ),
            )
        )
    assert morphz_points, "No matched MorphZ evidence estimates found"
    morphz_events, values, errors = np.array(morphz_points).T
    series.append(
        (
            f"MorphZ ({len(morphz_events)})",
            "#6551a0",
            "^",
            morphz_events,
            values,
            errors,
            1.3,
        )
    )

rerun_styles = cycle([("seagreen", "D"), ("#2864a0", "s"), ("#ad5c14", "v")])
for index, summary in enumerate(args.rerun_summary, start=1):
    with summary.open(newline="", encoding="utf-8") as stream:
        rerun_rows = [
            row for row in csv.DictReader(stream) if row["status"] == "converged"
        ]
    rerun_events = np.array([int(row["event"]) for row in rerun_rows], dtype=int)
    if (
        not len(rerun_events)
        or len(np.unique(rerun_events)) != len(rerun_events)
        or not np.isin(rerun_events, events).all()
    ):
        raise ValueError(
            "Expected distinct, matched injections with converged rerun results"
        )
    rerun_evidence = np.array([float(row["log_evidence"]) for row in rerun_rows])
    rerun_error = np.array([float(row["log_evidence_err"]) for row in rerun_rows])
    np.testing.assert_allclose(
        rerun_evidence - dynesty2000[rerun_events],
        [float(row["delta_logz_nis_reference"]) for row in rerun_rows],
        atol=1e-8,
        rtol=0,
        err_msg="Rerun results use different Dynesty 2000 reference values",
    )
    label = "NIS rerun" if len(args.rerun_summary) == 1 else f"NIS rerun {index}"
    plan_path = summary.with_name("plan.json")
    if plan_path.is_file():
        overrides = json.loads(plan_path.read_text()).get("overrides", [])
        if "--bandwidth-scale" in overrides:
            scale = overrides[overrides.index("--bandwidth-scale") + 1]
            label = f"NIS {scale}×"
    color, marker = next(rerun_styles)
    series.append(
        (
            f"{label} ({len(rerun_events)})",
            color,
            marker,
            rerun_events,
            rerun_evidence - reference[rerun_events],
            np.hypot(rerun_error, reference_error[rerun_events]),
            0,
        )
    )

shared_events = None
if args.rerun_summary:
    shared_events = events
    for _, _, _, series_events, _, _, _ in series:
        shared_events = np.intersect1d(shared_events, series_events)
    if not len(shared_events):
        raise ValueError("No injections shared by all plotted methods")
    hist.text(
        0.98,
        0.88,
        f"{len(shared_events)} shared injections",
        transform=hist.transAxes,
        ha="right",
        va="top",
        fontsize=8,
    )

offsets = (
    np.linspace(-0.3, 0.3, len(series))
    if len(args.rerun_summary) > 1
    else np.zeros(len(series))
)
for offset, (label, color, marker, series_events, values, errors, capsize) in zip(
    offsets, series
):
    assert np.isfinite(values).all() and np.all(errors > 0)
    lower_errors = errors
    if args.absolute:
        values = np.abs(values)
        # A signed interval crossing zero has an absolute lower endpoint of zero.
        lower_errors = np.minimum(values, errors)
    assert (
        min(values - lower_errors) >= ax.get_xlim()[0]
        and max(values + errors) < ax.get_xlim()[1]
    )
    hist_values = (
        values
        if shared_events is None
        else values[np.isin(series_events, shared_events)]
    )
    counts, _ = np.histogram(hist_values, bins=bins)
    assert counts.sum() == len(hist_values)
    occupied = np.flatnonzero(counts)
    first, end = occupied[0], occupied[-1] + 1
    hist.stairs(
        counts[first:end],
        bins[first : end + 1],
        color=color,
        lw=0.8,
        linestyle="--" if color == "#2864a0" else "-",
    )
    ax.errorbar(
        values,
        series_events + offset,
        xerr=(lower_errors, errors),
        fmt=marker,
        markersize=3.55,
        markeredgewidth=0.5,
        color=color,
        elinewidth=0.7,
        capsize=capsize,
        label=label,
    )
hist.set_ylim(bottom=0)
legend = ax.legend(
    loc="lower right",
    fontsize=8,
    facecolor="white",
    edgecolor=".25",
    framealpha=1,
    handlelength=1.6,
    borderpad=0.45,
)
legend.get_frame().set_linewidth(0.5)
title = "Dynesty vs NIS vs MorphZ" if show_morphz else "Dynesty vs NIS"
output = args.output or args.results.parent / (
    "BBH_evidence_vs_Dynesty4000_2026-11-06.pdf"
    if args.reference_live_points == 4000
    else "Dynesty_vs_NIS_vs_MorphZ_2026-11-06.pdf"
    if show_morphz
    else "Dynesty_vs_NIS_2026-11-06.pdf"
)
if args.absolute and args.output is None:
    output = output.with_stem(f"{output.stem}_absolute")
if args.rerun_summary and args.output is None:
    suffix = "with_rerun" if len(args.rerun_summary) == 1 else "with_reruns"
    output = output.with_stem(f"{output.stem}_{suffix}")
subject = (
    "Log evidence of each method minus its matched Dynesty reference. Error bars "
    "combine the reported method and reference errors in quadrature."
)
if args.absolute:
    subject += (
        " Points and uncertainty intervals are transformed to absolute differences."
    )
if shared_events is not None:
    subject += f" The histogram uses the {len(shared_events)} injections shared by all plotted methods."
fig.savefig(
    output,
    dpi=400,
    metadata={
        "Title": f"{title} | Dynesty {args.reference_live_points} reference | 100 BBH simulations",
        "Subject": subject,
    },
)
