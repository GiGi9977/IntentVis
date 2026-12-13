"""Controlled vocabulary shared by the intent step, the guideline cards and retrieval (agent.md §4).

  TASKS     what the user wants to do with the chart (Amar et al. 2005; Brehmer & Munzner 2013)
  PROBLEMS  what in the current chart blocks that task
  METHODS   techniques a user may name explicitly ("use a colour gradient")
  REGISTRY  the edit operations that cards recommend or forbid, with a tier: always = no data change;
            budgeted = bounded, disclosed distortion; authorized = changes what is shown (aggregation,
            filtering, re-expression), so it is only suggested unless the user asked for it.
Operators are names, not code: in E1-E3 the LLM carries out the edit by writing the spec.
"""
from __future__ import annotations

from dataclasses import dataclass

TASKS = ("locate", "distribution", "trend", "compare", "group", "anomaly")
PROBLEMS = ("occlusion", "low_salience", "hidden_pattern", "hidden_structure", "scale", "encoding_mismatch",
            "data_quality", "style")
METHODS = ("density_color", "aggregate", "log_scale", "jitter", "highlight", "relayout", "color_by_group", "annotate",
           "facet", "smooth", "bundle")
CHARTS = ("scatter", "line", "bar", "nodelink")


@dataclass(frozen=True)
class OperatorSpec:
    name: str
    tier: str  # always | budgeted | authorized
    charts: tuple[str, ...]
    description: str


_OPS = [
    # ---- always: appearance only, values and rows untouched
    OperatorSpec("set_opacity_size", "always", ("scatter",), "lower mark opacity / size (solver picks values)"),
    OperatorSpec("color_by_local_density", "always", ("scatter",),
                 "colour each point by how many points share its neighbourhood; dense drawn on top"),
    OperatorSpec("trend_overlay", "always", ("scatter", "line"),
                 "overlay a summary of y over x (binned median / smoother) on top of all points"),
    OperatorSpec("emphasize_targets", "always", ("scatter", "line", "bar", "nodelink"),
                 "accent colour + top layer (+ larger) for target items"),
    OperatorSpec("fade_context", "always", ("scatter", "line", "bar", "nodelink"),
                 "mute non-target items (grey / lower opacity) but keep them"),
    OperatorSpec("label_targets", "always", ("scatter", "line", "bar", "nodelink"), "text labels for target items"),
    OperatorSpec("color_by_group", "always", ("scatter", "line", "nodelink"), "categorical colour + legend by a group"),
    OperatorSpec("label_values", "always", ("scatter", "line", "bar", "nodelink"),
                 "print the value of a quantity on or next to its marks (legible on the background)"),
    OperatorSpec("annotate_boundary", "always", ("scatter", "line", "bar"),
                 "reference rule + note at a clipped / censored boundary; values unchanged"),
    OperatorSpec("enlarge_canvas", "always", ("scatter", "nodelink"), "more plot area / better aspect ratio"),
    OperatorSpec("fade_inter_group_edges", "always", ("nodelink",), "de-emphasise edges between groups"),
    OperatorSpec("change_color_scheme", "always", ("scatter", "line", "bar", "nodelink"),
                 "scheme type matched to data type (sequential/diverging/categorical), colour-blind safe"),
    OperatorSpec("change_mark", "always", ("scatter", "line", "bar"), "mark type that fits the data (e.g. line for time series)"),
    OperatorSpec("set_zero_baseline", "always", ("bar", "line", "scatter"), "include zero in a quantitative scale"),
    OperatorSpec("aspect_ratio", "always", ("scatter", "line"), "change plot width/height (e.g. bank slopes)"),
    # ---- budgeted: bounded, disclosed distortion of the visual mapping
    OperatorSpec("log_scale", "budgeted", ("scatter", "line"), "log scale on a skewed positive axis, labelled"),
    OperatorSpec("zoom_inset", "budgeted", ("scatter",), "focus+context inset of a dense region"),
    OperatorSpec("bounded_jitter", "budgeted", ("scatter",), "small disclosed jitter, only on discrete/ordinal axes"),
    OperatorSpec("relayout_spread", "budgeted", ("nodelink",), "re-run layout with more repulsion from current positions"),
    OperatorSpec("relayout_by_group", "budgeted", ("nodelink",), "layout that pulls group members together"),
    OperatorSpec("overlap_removal", "budgeted", ("nodelink",), "remove node overlap with minimal displacement"),
    OperatorSpec("edge_bundling", "budgeted", ("nodelink",), "bundle edges to show flow patterns"),
    # ---- authorized: changes what is shown
    OperatorSpec("hexbin_aggregate", "authorized", ("scatter",), "replace points by 2D bins coloured by count"),
    OperatorSpec("index_to_baseline", "authorized", ("line",), "re-express each series relative to its start (=100)"),
    OperatorSpec("sample_or_filter", "authorized", ("scatter", "line", "nodelink"), "show a subset of rows"),
    OperatorSpec("facet_by_group", "authorized", ("scatter", "line", "bar"), "small multiples by a group"),
    OperatorSpec("density_contours", "authorized", ("scatter",), "replace dense regions by density contours, keep outliers"),
    OperatorSpec("merge_categories", "authorized", ("scatter", "line", "bar", "nodelink"), "merge small categories into 'Other'"),
]
REGISTRY: dict[str, OperatorSpec] = {o.name: o for o in _OPS}
