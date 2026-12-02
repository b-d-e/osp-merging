# /// script
# requires-python = ">=3.11"
# dependencies = ["manim>=0.19", "numpy", "pillow"]
# ///
"""Generate light and dark OSP Merging animations (MP4 + palette-optimised GIF).

Requires ffmpeg, LaTeX and dvisvgm on PATH. The dark assets keep their original
osp_merging filenames; light assets use the osp_merging_light suffix.

Usage:
    uv run docs/make_animation.py                 # both themes
    uv run docs/make_animation.py --theme light   # just one theme
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from manim import (
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Circle,
    Create,
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    FadeTransform,
    GrowArrow,
    LaggedStart,
    Line,
    MathTex,
    Polygon,
    ReplacementTransform,
    RoundedRectangle,
    Scene,
    Succession,
    Text,
    Transform,
    ValueTracker,
    VGroup,
    always_redraw,
    config,
    interpolate_color,
    rate_functions,
)
from manim.utils.color import ManimColor
from PIL import Image, ImageColor

# Theme palettes include every surface, matrix cell and accent.
PALETTES = {
    "dark": {
        "BG_HEX": "#0E1116",
        "SURFACE_HEX": "#131C31",
        "TRACK_HEX": "#1E293B",
        "BORDER_HEX": "#283548",
        "MUTED_HEX": "#94A3B8",
        "DIM_HEX": "#475569",
        "TEXT_HEX": "#F8FAFC",
        "EXPERT_TICK_HEX": "#E2E8F0",
        "CYAN_HEX": "#22D3EE",
        "SKY_HEX": "#38BDF8",
        "EMERALD_HEX": "#10B981",
        "GREEN_LIGHT_HEX": "#34D399",
        "CORAL_HEX": "#F97316",
        "VIOLET_HEX": "#A78BFA",
        "ROSE_HEX": "#FB7185",
        "AMBER_HEX": "#F59E0B",
        "GOLD_HEX": "#FBBF24",
        "NEG_HEX": "#64748B",
        "ZERO_HEX": "#182236",
        "CELL_BORDER_HEX": "#334155",
        "MASK_LOW_HEX": "#162033",
        "MERGE_BLOCK_HEX": "#0F2937",
        "MERGE_SITE_HEX": "#164E63",
        "PLANE_HEX": "#122238",
        "PLANE_BORDER_HEX": "#334E68",
        "GRID_HEX": "#1E3A5F",
    },
    "light": {
        "BG_HEX": "#FFFFFF",
        "SURFACE_HEX": "#F6F8FA",
        "TRACK_HEX": "#E2E8F0",
        "BORDER_HEX": "#CBD5E1",
        "MUTED_HEX": "#475569",
        "DIM_HEX": "#64748B",
        "TEXT_HEX": "#1F2328",
        "EXPERT_TICK_HEX": "#334155",
        "CYAN_HEX": "#087E8B",
        "SKY_HEX": "#0369A1",
        "EMERALD_HEX": "#047857",
        "GREEN_LIGHT_HEX": "#047857",
        "CORAL_HEX": "#C2410C",
        "VIOLET_HEX": "#7C3AED",
        "ROSE_HEX": "#BE3455",
        "AMBER_HEX": "#A65C00",
        "GOLD_HEX": "#996000",
        "NEG_HEX": "#64748B",
        "ZERO_HEX": "#F1F5F9",
        "CELL_BORDER_HEX": "#CBD5E1",
        "MASK_LOW_HEX": "#F1F5F9",
        "MERGE_BLOCK_HEX": "#EAF4FA",
        "MERGE_SITE_HEX": "#CDECF3",
        "PLANE_HEX": "#E6F0FA",
        "PLANE_BORDER_HEX": "#94AFC8",
        "GRID_HEX": "#BDD0E3",
    },
}


COLORS: dict[str, str] = {}
TASK_COLORS: list[str] = []


def set_theme(theme: str) -> None:
    """Select a complete palette before constructing any scene objects."""
    COLORS.update(PALETTES[theme])
    TASK_COLORS[:] = [COLORS["CORAL_HEX"], COLORS["SKY_HEX"], COLORS["VIOLET_HEX"]]


set_theme("dark")

# 4x4 schematic weight updates for experts 1, 2, ..., K:
# Opposing rows cancel under 1/K Soup and global-scalar Task Arithmetic,
# while OSP per-row masks preserve each expert's active row(s).
EXPERT_MATRICES = [
    np.array(
        [
            [0.95, -0.80, 0.88, -0.82],
            [-0.85, 0.74, -0.78, 0.80],
            [-0.12, 0.08, -0.10, 0.06],
            [-0.78, 0.68, -0.74, -0.70],
        ]
    ),
    np.array(
        [
            [-0.88, 0.75, -0.82, 0.78],
            [0.94, -0.82, 0.86, -0.76],
            [-0.80, -0.72, 0.74, 0.68],
            [0.10, -0.08, 0.12, 0.08],
        ]
    ),
    np.array(
        [
            [-0.08, 0.06, -0.08, -0.06],
            [-0.10, 0.08, -0.06, -0.08],
            [0.92, 0.84, -0.86, -0.80],
            [0.88, -0.76, 0.90, 0.86],
        ]
    ),
]

OSP_ROW_MASKS = [
    np.array([0.96, 0.05, 0.06, 0.05]),
    np.array([0.05, 0.96, 0.05, 0.06]),
    np.array([0.06, 0.05, 0.95, 0.95]),
]


def surrounding_frame(
    mob: VGroup | MathTex | Text,
    pad_x: float = 0.08,
    pad_y: float = 0.08,
    stroke_hex: str | None = None,
    stroke_opacity: float = 0.9,
    fill_hex: str | None = None,
    fill_opacity: float = 0.0,
    corner_radius: float = 0.08,
) -> RoundedRectangle:
    """Create a tight rounded frame around a mobject."""
    frame = RoundedRectangle(
        corner_radius=corner_radius,
        width=mob.width + 2 * pad_x,
        height=mob.height + 2 * pad_y,
        stroke_color=stroke_hex or COLORS["DIM_HEX"],
        stroke_width=1.3,
        stroke_opacity=stroke_opacity,
        fill_color=fill_hex or COLORS["BG_HEX"],
        fill_opacity=fill_opacity,
    )
    frame.move_to(mob.get_center())
    return frame


def build_heatmap(
    values: np.ndarray,
    pos_hex: str,
    neg_hex: str | None = None,
    cell_w: float = 0.165,
    cell_h: float = 0.165,
    gap: float = 0.022,
) -> VGroup:
    """Render a 2D matrix as a crisp rounded-cell heatmap."""
    rows, cols = values.shape
    cells = VGroup()
    pos_col = ManimColor(pos_hex)
    neg_col = ManimColor(neg_hex or COLORS["NEG_HEX"])
    zero_col = ManimColor(COLORS["ZERO_HEX"])

    for r in range(rows):
        for c in range(cols):
            val = float(np.clip(values[r, c], -1.0, 1.0))
            mag = abs(val)
            fill = interpolate_color(zero_col, pos_col if val >= 0 else neg_col, mag**0.8)
            rect = RoundedRectangle(
                corner_radius=0.03,
                width=cell_w,
                height=cell_h,
                fill_color=fill,
                fill_opacity=0.98,
                stroke_color=COLORS["CELL_BORDER_HEX"],
                stroke_width=0.65,
            )
            x = (c - (cols - 1) / 2) * (cell_w + gap)
            y = ((rows - 1) / 2 - r) * (cell_h + gap)
            rect.move_to([x, y, 0])
            cells.add(rect)

    border = surrounding_frame(cells, pad_x=0.055, pad_y=0.055, stroke_hex=COLORS["NEG_HEX"])
    return VGroup(border, cells)


def build_mask_strip(
    weights: np.ndarray,
    accent_hex: str,
    cell_w: float = 0.115,
    cell_h: float = 0.165,
    gap: float = 0.022,
) -> VGroup:
    """Render a vertical column vector representing diag(d_{l,k}) row weights in [0, 1]."""
    rows = len(weights)
    cells = VGroup()
    hi_col = ManimColor(accent_hex)
    lo_col = ManimColor(COLORS["MASK_LOW_HEX"])

    for r in range(rows):
        w = float(np.clip(weights[r], 0.0, 1.0))
        fill = interpolate_color(lo_col, hi_col, w)
        rect = RoundedRectangle(
            corner_radius=0.03,
            width=cell_w,
            height=cell_h,
            fill_color=fill,
            fill_opacity=0.98,
            stroke_color=accent_hex if w > 0.5 else COLORS["CELL_BORDER_HEX"],
            stroke_width=1.15 if w > 0.5 else 0.65,
        )
        y = ((rows - 1) / 2 - r) * (cell_h + gap)
        rect.move_to([0, y, 0])
        cells.add(rect)

    border = surrounding_frame(
        cells,
        pad_x=0.04,
        pad_y=0.055,
        stroke_hex=accent_hex,
        stroke_opacity=0.8,
    )
    return VGroup(border, cells)


class OSPMergingHero(Scene):
    """Unified borderless animation: Architecture -> [Matrices + Output Projection | Live 8-Task Bars]."""

    def construct(self) -> None:
        self.camera.background_color = COLORS["BG_HEX"]

        # ==================================================================
        # SCENE 1: Network Architecture (~4.8s)
        # ==================================================================
        arch_group, highlight_site, arch_pulses = self._build_architecture()
        self.play(FadeIn(arch_group, shift=0.12 * UP), run_time=0.95)
        self.play(
            LaggedStart(*arch_pulses, lag_ratio=0.18),
            highlight_site.animate.set_stroke(COLORS["CYAN_HEX"], width=3.4),
            run_time=1.35,
        )
        self.wait(1.3)

        # ==================================================================
        # SCENE 2: Unified Side-by-Side View (Soup -> Task Arithmetic -> OSP)
        #   Top-Left:    Expert Matrices -> Merged Matrix
        #   Bottom-Left: 2D Calibration Output Space Projection
        #   Right Half:  Live 8-Task + Average Benchmark Bars
        # ==================================================================
        v_div = Line([-0.12, -3.45, 0], [-0.12, 3.45, 0], stroke_color=COLORS["BORDER_HEX"], stroke_width=1.2)
        h_div = Line([-6.55, 0.42, 0], [-0.42, 0.42, 0], stroke_color=COLORS["BORDER_HEX"], stroke_width=1.2)

        # --- Top-Left: Horizontal [Expert 1] [Expert 2] ... [Expert K] -> [Merged] ---
        xs = [-6.02, -4.70, -3.12]
        k_labels = ["1", "2", "K"]
        expert_groups = VGroup()
        masks = VGroup()
        mask_lbls = VGroup()
        soup_w = np.full(4, 1.0 / 3.0)

        for k in range(3):
            hm = build_heatmap(EXPERT_MATRICES[k], pos_hex=TASK_COLORS[k])
            ms = build_mask_strip(soup_w, accent_hex=COLORS["ROSE_HEX"])
            VGroup(ms, hm).arrange(RIGHT, buff=0.05).move_to([xs[k], 1.70, 0])

            lbl = MathTex(rf"\delta_\ell^{{({k_labels[k]})}}", font_size=21, color=TASK_COLORS[k]).next_to(
                hm, UP, buff=0.10
            )
            m_lbl = MathTex(r"\tfrac{1}{K}", font_size=16, color=COLORS["ROSE_HEX"]).next_to(ms, UP, buff=0.10)

            masks.add(ms)
            mask_lbls.add(m_lbl)
            expert_groups.add(VGroup(lbl, hm))

        dots_between = MathTex(r"\cdots", font_size=24, color=COLORS["MUTED_HEX"]).move_to([-3.91, 1.70, 0])
        expert_groups.add(dots_between)

        # Bottom-Left Output Space static plane & Right Half static benchmark tracks
        out_static, soup_out_grp, ta_out_grp, osp_out_grp = self._build_output_space()
        bench_static, exp_ticks, trackers, stage_tracker, soup_ticks, ta_ticks = self._build_benchmarks()
        dynamic_bars = self._build_dynamic_bars(trackers, stage_tracker)

        # Real Mistral-7B K=8 public LoRA accuracies (Table 2 & Fig. 7a):
        soup_targets = [33.8, 68.9, 55.3, 66.2, 52.8, 75.5, 47.2, 52.4, 56.5]
        ta_targets = [76.0, 55.0, 81.0, 70.0, 56.0, 83.0, 43.0, 59.0, 65.0]
        osp_targets = [89.6, 94.6, 95.6, 87.6, 99.2, 92.3, 100.0, 80.6, 92.4]
        n_rows = len(osp_targets)

        zoom_ghost = highlight_site.copy()
        self.add(zoom_ghost)
        self.play(
            FadeOut(arch_group),
            zoom_ghost.animate.move_to([-4.60, 1.70, 0]).scale(2.0).set_opacity(0.0),
            LaggedStart(*[FadeIn(eg, scale=0.9) for eg in expert_groups], lag_ratio=0.10),
            FadeIn(v_div),
            FadeIn(h_div),
            FadeIn(out_static),
            FadeIn(bench_static),
            FadeIn(exp_ticks),
            run_time=1.5,
            rate_func=rate_functions.ease_in_out_cubic,
        )
        self.remove(zoom_ghost)
        self.add(dynamic_bars, exp_ticks)
        self.wait(0.4)

        # ------------------------------------------------------------------
        # STEP A: Model Soup (1/K)
        # ------------------------------------------------------------------
        soup_eq = self._make_eq_pill(
            r"\text{Soup:}\;\; \frac{1}{K}\sum_{k=1}^{K} \delta_\ell^{(k)}",
            COLORS["ROSE_HEX"],
            COLORS["ROSE_HEX"],
        )
        merge_arrow = Arrow(
            [-2.48, 1.70, 0],
            [-1.82, 1.70, 0],
            buff=0.03,
            stroke_width=2.5,
            tip_length=0.17,
            max_tip_length_to_length_ratio=0.9,
            max_stroke_width_to_length_ratio=20.0,
            color=COLORS["ROSE_HEX"],
        )
        soup_vals = sum(EXPERT_MATRICES) / 3.0
        merged_hm = build_heatmap(
            soup_vals,
            pos_hex=COLORS["ROSE_HEX"],
            neg_hex=COLORS["NEG_HEX"],
            cell_w=0.20,
            cell_h=0.20,
            gap=0.025,
        ).move_to([-1.14, 1.70, 0])
        merged_lbl = Text("Merged", font_size=14, color=COLORS["MUTED_HEX"]).next_to(merged_hm, UP, buff=0.10)

        soup_note = Text("Opposing rows cancel out", font_size=15, color=COLORS["ROSE_HEX"]).move_to([-3.55, 0.78, 0])

        # 1. Merge matrices in Top-Left
        self.play(
            FadeIn(masks, shift=0.05 * RIGHT),
            FadeIn(mask_lbls),
            FadeIn(soup_eq),
            GrowArrow(merge_arrow),
            FadeIn(merged_hm, scale=0.92),
            FadeIn(merged_lbl),
            FadeIn(soup_note),
            run_time=1.15,
        )
        self.wait(0.35)

        # 2. Side-by-side: plot Soup projection (Bottom-Left) + fill Soup bars (Right)!
        self.play(
            GrowArrow(soup_out_grp[0]),
            FadeIn(soup_out_grp[1]),
            FadeIn(soup_out_grp[2]),
            Create(soup_out_grp[3]),
            FadeIn(soup_out_grp[4]),
            *[trackers[i].animate.set_value(soup_targets[i]) for i in range(n_rows)],
            run_time=1.4,
            rate_func=rate_functions.ease_out_cubic,
        )
        self.wait(2.1)

        # ------------------------------------------------------------------
        # STEP B: Task Arithmetic (lambda* sum_k delta_l^(k))
        # ------------------------------------------------------------------
        ta_lambda = 0.62
        ta_w = np.full(4, ta_lambda)
        ta_masks = VGroup(
            *[build_mask_strip(ta_w, accent_hex=COLORS["AMBER_HEX"]).move_to(masks[k].get_center()) for k in range(3)]
        )
        ta_mask_lbls = VGroup(
            *[
                MathTex(r"\lambda^\star", font_size=17, color=COLORS["GOLD_HEX"]).move_to(mask_lbls[k].get_center())
                for k in range(3)
            ]
        )
        ta_eq = self._make_eq_pill(
            r"\text{Task Arithmetic:}\;\; \lambda^\star \sum_{k=1}^{K} \delta_\ell^{(k)}",
            COLORS["GOLD_HEX"],
            COLORS["AMBER_HEX"],
        )
        merge_arrow_ta = Arrow(
            [-2.48, 1.70, 0],
            [-1.82, 1.70, 0],
            buff=0.03,
            stroke_width=2.5,
            tip_length=0.17,
            max_tip_length_to_length_ratio=0.9,
            max_stroke_width_to_length_ratio=20.0,
            color=COLORS["GOLD_HEX"],
        )
        merged_hm_ta = build_heatmap(
            ta_lambda * sum(EXPERT_MATRICES),
            pos_hex=COLORS["GOLD_HEX"],
            neg_hex=COLORS["NEG_HEX"],
            cell_w=0.20,
            cell_h=0.20,
            gap=0.025,
        ).move_to(merged_hm.get_center())
        ta_note = MathTex(
            r"\text{Global scalar }\lambda^\star\text{ — row conflicts remain}",
            font_size=18,
            color=COLORS["GOLD_HEX"],
        ).move_to([-3.55, 0.78, 0])

        # 1. Update matrices in Top-Left
        self.play(
            Transform(masks, ta_masks),
            ReplacementTransform(mask_lbls, ta_mask_lbls),
            FadeTransform(soup_eq, ta_eq),
            Transform(merge_arrow, merge_arrow_ta),
            Transform(merged_hm, merged_hm_ta),
            FadeOut(soup_note),
            FadeIn(ta_note),
            run_time=1.2,
            rate_func=rate_functions.ease_in_out_cubic,
        )
        self.wait(0.35)

        # 2. Side-by-side: slide along 1D ray (Bottom-Left) + shift Task Arithmetic bars (Right)!
        self.add(soup_ticks)
        self.bring_to_front(exp_ticks)
        self.play(
            Create(ta_out_grp[0]),
            FadeIn(ta_out_grp[1]),
            soup_out_grp[0].animate.set_opacity(0.28),
            soup_out_grp[1].animate.set_opacity(0.32),
            soup_out_grp[2].animate.set_opacity(0.32),
            FadeOut(soup_out_grp[3]),
            FadeOut(soup_out_grp[4]),
            GrowArrow(ta_out_grp[2]),
            FadeIn(ta_out_grp[3]),
            FadeIn(ta_out_grp[4]),
            Create(ta_out_grp[5]),
            stage_tracker.animate.set_value(1.0),
            *[trackers[i].animate.set_value(ta_targets[i]) for i in range(n_rows)],
            run_time=1.5,
            rate_func=rate_functions.ease_in_out_cubic,
        )
        self.wait(2.2)

        # ------------------------------------------------------------------
        # STEP C: OSP (Per-Row Projection)
        # ------------------------------------------------------------------
        osp_masks = VGroup(
            *[
                build_mask_strip(OSP_ROW_MASKS[k], accent_hex=TASK_COLORS[k]).move_to(masks[k].get_center())
                for k in range(3)
            ]
        )
        osp_mask_lbls = VGroup(
            *[
                MathTex(rf"d_{{{k_labels[k]}}}^\star", font_size=17, color=COLORS["CYAN_HEX"]).move_to(
                    ta_mask_lbls[k].get_center()
                )
                for k in range(3)
            ]
        )
        osp_eq = self._make_eq_pill(
            r"\text{OSP:}\;\; \sum_{k=1}^{K} \operatorname{diag}(d_k^\star)\,\delta_\ell^{(k)}",
            COLORS["CYAN_HEX"],
            COLORS["CYAN_HEX"],
        )
        merge_arrow_osp = Arrow(
            [-2.48, 1.70, 0],
            [-1.82, 1.70, 0],
            buff=0.03,
            stroke_width=2.8,
            tip_length=0.17,
            max_tip_length_to_length_ratio=0.9,
            max_stroke_width_to_length_ratio=20.0,
            color=COLORS["CYAN_HEX"],
        )
        osp_vals = sum(np.diag(OSP_ROW_MASKS[k]) @ EXPERT_MATRICES[k] for k in range(3))
        merged_hm_osp = build_heatmap(
            osp_vals,
            pos_hex=COLORS["CYAN_HEX"],
            neg_hex=COLORS["VIOLET_HEX"],
            cell_w=0.20,
            cell_h=0.20,
            gap=0.025,
        ).move_to(merged_hm.get_center())
        osp_note = MathTex(
            r"\text{Per-row weights }d^\star\text{ preserve active task rows}",
            font_size=18,
            color=COLORS["GREEN_LIGHT_HEX"],
        ).move_to([-3.55, 0.78, 0])

        # 1. Update matrices & row masks in Top-Left
        self.play(
            Transform(masks, osp_masks),
            ReplacementTransform(ta_mask_lbls, osp_mask_lbls),
            FadeTransform(ta_eq, osp_eq),
            Transform(merge_arrow, merge_arrow_osp),
            Transform(merged_hm, merged_hm_osp),
            FadeOut(ta_note),
            FadeIn(osp_note),
            run_time=1.35,
            rate_func=rate_functions.ease_in_out_cubic,
        )
        self.wait(0.45)

        # 2. Side-by-side: step off 1D ray to orthogonal foot (Bottom-Left) + surge OSP bars (Right)!
        self.add(ta_ticks)
        self.bring_to_front(exp_ticks)
        self.play(
            FadeIn(osp_out_grp[0]),
            Create(osp_out_grp[1]),
            FadeIn(osp_out_grp[2]),
            ta_out_grp[0].animate.set_opacity(0.30),
            FadeOut(ta_out_grp[1]),
            ta_out_grp[2].animate.set_opacity(0.28),
            ta_out_grp[3].animate.set_opacity(0.32),
            ta_out_grp[4].animate.set_opacity(0.32),
            FadeOut(ta_out_grp[5]),
            GrowArrow(osp_out_grp[3]),
            FadeIn(osp_out_grp[4]),
            FadeIn(osp_out_grp[5]),
            FadeIn(osp_out_grp[6]),
            stage_tracker.animate.set_value(2.0),
            *[trackers[i].animate.set_value(osp_targets[i]) for i in range(n_rows)],
            run_time=1.8,
            rate_func=rate_functions.ease_out_cubic,
        )

        # Comfortable hold on the completed side-by-side frame
        self.wait(3.8)

        # Clean fade out to loop seamlessly back to Scene 1
        everything = VGroup(
            v_div,
            h_div,
            expert_groups,
            masks,
            osp_mask_lbls,
            osp_eq,
            merge_arrow,
            merged_hm,
            merged_lbl,
            osp_note,
            out_static,
            soup_out_grp[0],
            soup_out_grp[1],
            soup_out_grp[2],
            ta_out_grp[0],
            ta_out_grp[2],
            ta_out_grp[3],
            ta_out_grp[4],
            osp_out_grp,
            bench_static,
            soup_ticks,
            ta_ticks,
            dynamic_bars,
            exp_ticks,
        )
        self.play(FadeOut(everything), run_time=0.85)

    # ----------------------------------------------------------------------
    # Builders
    # ----------------------------------------------------------------------
    def _make_tick(self, x: float, y: float, half_h: float, hex_col: str, width: float) -> VGroup:
        """Crisp vertical reference tick with contrasting halo so it stays sharp at GIF resolution."""
        halo = Line(
            [x, y - half_h, 0],
            [x, y + half_h, 0],
            stroke_color=COLORS["BG_HEX"],
            stroke_width=width + 2.2,
            stroke_opacity=0.85,
        )
        fg = Line(
            [x, y - half_h, 0],
            [x, y + half_h, 0],
            stroke_color=hex_col,
            stroke_width=width,
        )
        grp = VGroup(halo, fg)
        grp.set_z_index(5)
        return grp

    def _make_eq_pill(self, tex_str: str, text_hex: str, border_hex: str) -> VGroup:
        tex = MathTex(tex_str, font_size=21, color=text_hex).move_to([-3.55, 3.06, 0])
        bg = surrounding_frame(
            tex,
            pad_x=0.18,
            pad_y=0.09,
            stroke_hex=border_hex,
            stroke_opacity=0.65,
            fill_hex=COLORS["SURFACE_HEX"],
            fill_opacity=0.96,
        )
        return VGroup(bg, tex)

    def _build_architecture(self) -> tuple[VGroup, RoundedRectangle, list[Succession]]:
        """Minimal, centered network diagram."""
        headline = MathTex(
            r"K \text{ fine-tuned experts } ",
            font_size=27,
            color=COLORS["TEXT_HEX"],
        ).move_to([0.0, 2.15, 0])

        inp = RoundedRectangle(
            corner_radius=0.12,
            width=1.20,
            height=0.95,
            fill_color=COLORS["SURFACE_HEX"],
            fill_opacity=0.95,
            stroke_color=COLORS["MUTED_HEX"],
            stroke_width=1.5,
        ).move_to([-4.95, 0.05, 0])
        inp_lbl = MathTex(r"x", font_size=30, color=COLORS["TEXT_HEX"]).move_to(inp)

        frozen = VGroup()
        for idx, x_pos in enumerate([-3.10, -1.90]):
            blk = RoundedRectangle(
                corner_radius=0.12,
                width=0.92,
                height=1.65,
                fill_color=COLORS["SURFACE_HEX"],
                fill_opacity=0.95,
                stroke_color=COLORS["DIM_HEX"],
                stroke_width=1.5,
            ).move_to([x_pos, 0.05, 0])
            lbl = Text("L1" if idx == 0 else "···", font_size=16, color=COLORS["MUTED_HEX"]).move_to(blk)
            frozen.add(VGroup(blk, lbl))

        frozen_sub = MathTex(r"\text{Frozen }\theta_0", font_size=21, color=COLORS["MUTED_HEX"]).move_to(
            [-2.50, -1.25, 0]
        )

        merge_blocks = VGroup()
        highlight_site = None
        for idx, x_pos in enumerate([-0.15, 1.15, 2.45]):
            outer = RoundedRectangle(
                corner_radius=0.12,
                width=1.02,
                height=1.95,
                fill_color=COLORS["MERGE_BLOCK_HEX"],
                fill_opacity=0.95,
                stroke_color=COLORS["SKY_HEX"],
                stroke_width=1.8,
            ).move_to([x_pos, 0.05, 0])
            site = RoundedRectangle(
                corner_radius=0.08,
                width=0.76,
                height=0.70,
                fill_color=COLORS["MERGE_SITE_HEX"],
                fill_opacity=0.95,
                stroke_color=COLORS["CYAN_HEX"],
                stroke_width=1.7,
            ).move_to([x_pos, -0.10, 0])
            w_lbl = MathTex(r"W_\ell", font_size=22, color=COLORS["TEXT_HEX"]).move_to(site)
            if idx == 2:
                highlight_site = site
            merge_blocks.add(VGroup(outer, site, w_lbl))

        merge_sub = MathTex(r"\text{Merge Sites }W_\ell", font_size=22, color=COLORS["CYAN_HEX"]).move_to(
            [1.15, -1.28, 0]
        )

        out = RoundedRectangle(
            corner_radius=0.12,
            width=1.65,
            height=1.15,
            fill_color=COLORS["SURFACE_HEX"],
            fill_opacity=0.95,
            stroke_color=COLORS["EMERALD_HEX"],
            stroke_width=1.7,
        ).move_to([4.70, 0.05, 0])
        out_lbl = MathTex(r"f(x;\theta)", font_size=26, color=COLORS["TEXT_HEX"]).move_to(out)

        arrows = VGroup(
            Arrow(
                [-4.30, 0.05, 0],
                [-3.60, 0.05, 0],
                buff=0.03,
                stroke_width=2.2,
                tip_length=0.18,
                max_tip_length_to_length_ratio=0.9,
                color=COLORS["MUTED_HEX"],
            ),
            Arrow(
                [-1.40, 0.05, 0],
                [-0.70, 0.05, 0],
                buff=0.03,
                stroke_width=2.2,
                tip_length=0.18,
                max_tip_length_to_length_ratio=0.9,
                color=COLORS["MUTED_HEX"],
            ),
            Arrow(
                [3.00, 0.05, 0],
                [3.82, 0.05, 0],
                buff=0.03,
                stroke_width=2.2,
                tip_length=0.18,
                max_tip_length_to_length_ratio=0.9,
                color=COLORS["MUTED_HEX"],
            ),
        )

        pulses: list[Succession] = []
        for k in range(3):
            y_off = 0.05 + (k - 1) * 0.18
            dot = Dot([-4.25, y_off, 0], radius=0.065, color=TASK_COLORS[k]).set_opacity(0.0)
            pulses.append(
                Succession(
                    dot.animate(run_time=0.12).set_opacity(1.0),
                    dot.animate(run_time=0.85).move_to([3.80, y_off, 0]),
                    dot.animate(run_time=0.18).set_opacity(0.0),
                )
            )

        assert highlight_site is not None
        grp = VGroup(headline, inp, inp_lbl, frozen, frozen_sub, merge_blocks, merge_sub, out, out_lbl, arrows)
        return grp, highlight_site, pulses

    def _build_output_space(self) -> tuple[VGroup, VGroup, VGroup, VGroup]:
        """Bottom-Left 2D subspace plane S in Calibration Output Space."""
        hdr = Text("Calibration Output Space", font_size=17, color=COLORS["TEXT_HEX"], weight="BOLD").move_to(
            [-3.55, 0.06, 0]
        )

        plane_center = np.array([-3.58, -2.02, 0.0])
        e1 = np.array([1.95, 0.34, 0.0])
        e2 = np.array([0.70, -0.56, 0.0])

        c00 = plane_center - e1 - e2
        c10 = plane_center + e1 - e2
        c11 = plane_center + e1 + e2
        c01 = plane_center - e1 + e2

        plane = Polygon(
            c00,
            c10,
            c11,
            c01,
            fill_color=COLORS["PLANE_HEX"],
            fill_opacity=0.72,
            stroke_color=COLORS["PLANE_BORDER_HEX"],
            stroke_width=1.7,
        )
        grid_lines = VGroup(
            Line(plane_center - e1, plane_center + e1, stroke_color=COLORS["GRID_HEX"], stroke_width=1.0),
            Line(plane_center - e2, plane_center + e2, stroke_color=COLORS["GRID_HEX"], stroke_width=1.0),
        )
        plane_lbl = MathTex(
            r"\mathcal{S} = \{\mathbf{f}_0 + \mathbf{A}d\}",
            font_size=17,
            color=COLORS["SKY_HEX"],
        ).move_to(c11 + np.array([-0.48, -0.36, 0.0]))

        base_pt = plane_center - 0.64 * e1 + 0.02 * e2
        ray_step = 0.46 * e1 + 0.26 * e2

        soup_pt = base_pt + 0.80 * ray_step
        ta_pt = base_pt + 1.46 * ray_step
        proj_pt = plane_center + 0.38 * e1 - 0.25 * e2
        target_pt = proj_pt + np.array([0.0, 1.50, 0.0])

        base_dot = Dot(base_pt, radius=0.065, color=COLORS["MUTED_HEX"])
        base_lbl = MathTex(r"\text{Base }\mathbf{f}_0", font_size=17, color=COLORS["MUTED_HEX"]).move_to(
            base_pt + np.array([0.04, 0.28, 0.0])
        )

        target_dot = Dot(target_pt, radius=0.08, color=COLORS["EXPERT_TICK_HEX"])
        target_ring = Circle(radius=0.14, stroke_color=COLORS["EXPERT_TICK_HEX"], stroke_width=1.6).move_to(target_pt)
        target_lbl = MathTex(
            r"\text{Expert outputs }\mathbf{y}", font_size=18, color=COLORS["EXPERT_TICK_HEX"]
        ).next_to(target_ring, LEFT, buff=0.14)

        static_grp = VGroup(
            hdr,
            plane,
            grid_lines,
            plane_lbl,
            base_dot,
            base_lbl,
            target_dot,
            target_ring,
            target_lbl,
        )

        # 1. Soup
        soup_arrow = Arrow(
            base_pt,
            soup_pt,
            buff=0.0,
            stroke_width=3.2,
            tip_length=0.17,
            max_tip_length_to_length_ratio=0.9,
            max_stroke_width_to_length_ratio=20.0,
            color=COLORS["ROSE_HEX"],
        )
        soup_dot = Dot(soup_pt, radius=0.06, color=COLORS["ROSE_HEX"])
        soup_lbl = Text("Soup", font_size=13, color=COLORS["ROSE_HEX"]).move_to(soup_pt + np.array([-0.04, -0.25, 0.0]))
        soup_err = DashedLine(soup_pt, target_pt, dash_length=0.08, stroke_color=COLORS["ROSE_HEX"], stroke_width=1.9)
        soup_err_lbl = Text("Large error", font_size=13, color=COLORS["ROSE_HEX"]).move_to(
            (soup_pt + target_pt) / 2 + np.array([-0.78, 0.08, 0.0])
        )
        soup_grp = VGroup(soup_arrow, soup_dot, soup_lbl, soup_err, soup_err_lbl)

        # 2. Task Arithmetic (slides along the 1D ray)
        ray_1d = DashedLine(
            base_pt - 0.14 * ray_step,
            base_pt + 1.86 * ray_step,
            dash_length=0.065,
            stroke_color=COLORS["AMBER_HEX"],
            stroke_width=1.7,
            stroke_opacity=0.8,
        )
        ray_lbl = MathTex(r"\text{1D ray }(\lambda)", font_size=15, color=COLORS["GOLD_HEX"]).move_to(
            base_pt + 1.86 * ray_step + np.array([0.42, 0.08, 0.0])
        )
        ta_arrow = Arrow(
            base_pt,
            ta_pt,
            buff=0.0,
            stroke_width=3.4,
            tip_length=0.17,
            max_tip_length_to_length_ratio=0.9,
            max_stroke_width_to_length_ratio=20.0,
            color=COLORS["GOLD_HEX"],
        )
        ta_dot = Dot(ta_pt, radius=0.065, color=COLORS["GOLD_HEX"])
        ta_lbl = Text("Task Arith.", font_size=13, color=COLORS["GOLD_HEX"]).move_to(
            ta_pt + np.array([0.10, -0.25, 0.0])
        )
        ta_err = DashedLine(ta_pt, target_pt, dash_length=0.08, stroke_color=COLORS["GOLD_HEX"], stroke_width=1.9)
        ta_grp = VGroup(ray_1d, ray_lbl, ta_arrow, ta_dot, ta_lbl, ta_err)

        # 3. OSP orthogonal projection
        plane_glow = Polygon(
            c00,
            c10,
            c11,
            c01,
            fill_opacity=0.0,
            stroke_color=COLORS["SKY_HEX"],
            stroke_width=2.1,
            stroke_opacity=0.75,
        )
        proj_drop = DashedLine(target_pt, proj_pt, dash_length=0.07, stroke_color=COLORS["CYAN_HEX"], stroke_width=2.2)

        u_osp = (proj_pt - base_pt) / np.linalg.norm(proj_pt - base_pt)
        n_up = np.array([0.0, 1.0, 0.0])
        ra = 0.14
        right_angle = Polygon(
            proj_pt,
            proj_pt - ra * u_osp,
            proj_pt - ra * u_osp + ra * n_up,
            proj_pt + ra * n_up,
            stroke_color=COLORS["CYAN_HEX"],
            stroke_width=1.5,
            fill_opacity=0.0,
        )

        osp_arrow = Arrow(
            base_pt,
            proj_pt,
            buff=0.0,
            stroke_width=3.8,
            tip_length=0.19,
            max_tip_length_to_length_ratio=0.9,
            max_stroke_width_to_length_ratio=20.0,
            color=COLORS["EMERALD_HEX"],
        )
        proj_dot = Dot(proj_pt, radius=0.07, color=COLORS["EMERALD_HEX"])
        osp_lbl = MathTex(
            r"\mathbf{f}_0 + \mathbf{A}d^\star",
            font_size=18,
            color=COLORS["GREEN_LIGHT_HEX"],
        ).move_to(proj_pt + np.array([0.74, 0.06, 0.0]))

        mse_note = MathTex(
            r"\text{Linearised MSE: }\min_{d \in [0,1]} \|\mathbf{f}_0 + \mathbf{A}d - \mathbf{y}\|_2^2",
            font_size=17,
            color=COLORS["CYAN_HEX"],
        ).move_to([-3.55, -3.32, 0])

        osp_grp = VGroup(plane_glow, proj_drop, right_angle, osp_arrow, proj_dot, osp_lbl, mse_note)
        return static_grp, soup_grp, ta_grp, osp_grp

    def _build_benchmarks(
        self,
    ) -> tuple[VGroup, VGroup, list[ValueTracker], ValueTracker, VGroup, VGroup]:
        """Right-Half live 8-Task + Average bar chart alongside the projection diagram."""
        hdr = Text(
            "Mistral-7B · 8 Merged LoRA Experts",
            font_size=19,
            color=COLORS["TEXT_HEX"],
            weight="BOLD",
        ).move_to([3.45, 3.15, 0])

        leg_soup = VGroup(
            Line([0, -0.08, 0], [0, 0.08, 0], stroke_color=COLORS["ROSE_HEX"], stroke_width=2.6),
            Text("Soup", font_size=12, color=COLORS["ROSE_HEX"]),
        ).arrange(RIGHT, buff=0.07)
        leg_ta = VGroup(
            Line([0, -0.08, 0], [0, 0.08, 0], stroke_color=COLORS["GOLD_HEX"], stroke_width=2.6),
            Text("Task Arith.", font_size=12, color=COLORS["GOLD_HEX"]),
        ).arrange(RIGHT, buff=0.07)
        leg_osp = VGroup(
            Dot(radius=0.055, color=COLORS["EMERALD_HEX"]),
            Text("OSP", font_size=12, color=COLORS["GREEN_LIGHT_HEX"], weight="BOLD"),
        ).arrange(RIGHT, buff=0.07)
        leg_exp = VGroup(
            Line([0, -0.08, 0], [0, 0.08, 0], stroke_color=COLORS["EXPERT_TICK_HEX"], stroke_width=2.6),
            Text("Expert", font_size=12, color=COLORS["EXPERT_TICK_HEX"]),
        ).arrange(RIGHT, buff=0.07)
        legend = VGroup(leg_soup, leg_ta, leg_osp, leg_exp).arrange(RIGHT, buff=0.28).move_to([3.45, 2.58, 0])

        rows_meta = [
            ("MNLI", 92.7, 1.92),
            ("WordCount", 98.5, 1.40),
            ("ATOMIC", 96.1, 0.88),
            ("SNLI", 86.6, 0.36),
            ("WinoMT", 99.7, -0.16),
            ("ROOT09", 93.4, -0.68),
            ("MultiWOZ", 100.0, -1.20),
            ("Twitter", 90.7, -1.72),
            ("Average", 94.7, -2.62),
        ]
        soup_vals = [33.8, 68.9, 55.3, 66.2, 52.8, 75.5, 47.2, 52.4, 56.5]
        ta_vals = [76.0, 55.0, 81.0, 70.0, 56.0, 83.0, 43.0, 59.0, 65.0]
        bar_x0 = 1.72
        bar_full_w = 4.05

        static_items = VGroup(hdr, legend)
        exp_ticks = VGroup()
        trackers: list[ValueTracker] = []
        soup_ticks = VGroup()
        ta_ticks = VGroup()

        sep = Line([0.28, -2.16, 0], [6.62, -2.16, 0], stroke_color=COLORS["BORDER_HEX"], stroke_width=1.2)
        static_items.add(sep)

        for idx, (name, exp_acc, y_pos) in enumerate(rows_meta):
            is_avg = idx == 8
            lbl = Text(
                name,
                font_size=14 if not is_avg else 16,
                color=COLORS["TEXT_HEX"] if is_avg else COLORS["MUTED_HEX"],
                weight="BOLD" if is_avg else "NORMAL",
            )
            lbl.move_to([1.54 - lbl.width / 2, y_pos, 0])

            track = RoundedRectangle(
                corner_radius=0.055,
                width=bar_full_w,
                height=0.24 if not is_avg else 0.33,
                fill_color=COLORS["TRACK_HEX"],
                fill_opacity=0.95,
                stroke_width=0.0,
            ).move_to([bar_x0 + bar_full_w / 2, y_pos, 0])

            tick_h = 0.155 if not is_avg else 0.205
            exp_x = bar_x0 + (exp_acc / 100.0) * bar_full_w
            exp_ticks.add(self._make_tick(exp_x, y_pos, tick_h, COLORS["EXPERT_TICK_HEX"], 2.5))

            sx = bar_x0 + (soup_vals[idx] / 100.0) * bar_full_w
            soup_ticks.add(self._make_tick(sx, y_pos, tick_h - 0.015, COLORS["ROSE_HEX"], 2.4))

            tx = bar_x0 + (ta_vals[idx] / 100.0) * bar_full_w
            ta_ticks.add(self._make_tick(tx, y_pos, tick_h - 0.015, COLORS["GOLD_HEX"], 2.4))

            static_items.add(lbl, track)
            trackers.append(ValueTracker(1.0))

        return static_items, exp_ticks, trackers, ValueTracker(0.0), soup_ticks, ta_ticks

    def _build_dynamic_bars(
        self,
        trackers: list[ValueTracker],
        stage_tracker: ValueTracker,
    ) -> VGroup:
        """Reactive horizontal bars updating live alongside the output-space projections."""
        y_positions = [1.92, 1.40, 0.88, 0.36, -0.16, -0.68, -1.20, -1.72, -2.62]
        bar_x0 = 1.72
        bar_full_w = 4.05
        soup_col = ManimColor(COLORS["ROSE_HEX"])
        ta_col = ManimColor(COLORS["GOLD_HEX"])
        osp_col = ManimColor(COLORS["EMERALD_HEX"])
        osp_avg_col = ManimColor(COLORS["CYAN_HEX"])

        text_cache: dict[tuple[str, str, bool], Text] = {}

        def render_all() -> VGroup:
            grp = VGroup()
            st = float(np.clip(stage_tracker.get_value(), 0.0, 2.0))
            for idx, (tr, y_pos) in enumerate(zip(trackers, y_positions, strict=True)):
                val = float(np.clip(tr.get_value(), 0.5, 100.0))
                w = max(0.05, (val / 100.0) * bar_full_w)
                is_avg = idx == 8
                final_col = osp_avg_col if is_avg else osp_col
                if st <= 1.0:
                    col = interpolate_color(soup_col, ta_col, st)
                else:
                    col = interpolate_color(ta_col, final_col, st - 1.0)

                bar = RoundedRectangle(
                    corner_radius=0.055,
                    width=w,
                    height=0.24 if not is_avg else 0.33,
                    fill_color=col,
                    fill_opacity=0.96,
                    stroke_width=0.0,
                ).move_to([bar_x0 + w / 2, y_pos, 0])

                pct_str = f"{val:.1f}%" if is_avg else f"{val:.0f}%"
                key = (pct_str, col.to_hex(), is_avg)
                if key not in text_cache:
                    text_cache[key] = Text(
                        pct_str,
                        font_size=13 if not is_avg else 15,
                        color=col,
                        weight="BOLD" if is_avg else "MEDIUM",
                    )
                pct = text_cache[key].copy()
                pct.move_to([5.92 + pct.width / 2, y_pos, 0])
                grp.add(bar, pct)
            return grp

        return always_redraw(render_all)


def pin_gif_background(path: Path, color: str) -> None:
    """Correct H.264 colour drift in GIF colour tables without re-encoding frames."""
    with Image.open(path) as gif:
        encoded = bytes(gif.convert("RGB").getpixel((0, 0)))
    desired = bytes(ImageColor.getrgb(color))
    data = bytearray(path.read_bytes())

    def recolor_table(offset: int, packed: int) -> int:
        if packed & 0x80:
            end = offset + 3 * (2 ** ((packed & 7) + 1))
            for index in range(offset, end, 3):
                if data[index : index + 3] == encoded:
                    data[index : index + 3] = desired
            return end
        return offset

    offset = recolor_table(13, data[10])  # Global colour table after logical screen descriptor.
    while data[offset] != 0x3B:  # GIF trailer.
        marker = data[offset]
        if marker == 0x21:  # Extension introducer and label, followed by data sub-blocks.
            offset += 2
        elif marker == 0x2C:  # Image descriptor, optional local colour table, LZW code size.
            offset = recolor_table(offset + 10, data[offset + 9]) + 1
        else:
            raise ValueError(f"Unexpected GIF block marker: {marker:#x}")
        while data[offset]:
            offset += data[offset] + 1
        offset += 1
    path.write_bytes(data)


def render_assets(out_dir: Path, theme: str, media_dir: Path) -> None:
    """Render MP4 + smooth, low-RAM 20fps (exact 5cs) GitHub README GIF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    set_theme(theme)

    config.media_dir = str(media_dir)
    config.pixel_width = 1600
    config.pixel_height = 900
    config.frame_rate = 20  # 100 / 20 = exact 5 centiseconds per GIF frame (zero clock jitter)
    config.verbosity = "WARNING"

    scene = OSPMergingHero()
    scene.render()

    mp4_src = Path(scene.renderer.file_writer.movie_file_path)
    # Preserve the existing dark asset URLs.
    stem = "osp_merging" if theme == "dark" else "osp_merging_light"
    mp4_dst = out_dir / f"{stem}.mp4"
    gif_dst = out_dir / f"{stem}.gif"
    shutil.copy2(mp4_src, mp4_dst)

    # Smooth GitHub GIF at 864x486 (16:9 matching GitHub's 830px README width) @ native 20fps (5cs):
    # Collapse static wait() frames (mpdecimate) so every motion frame keeps an exact 50ms step
    # while reducing the number of decoded frames held by the browser.
    palette = media_dir / "palette.png"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(mp4_dst),
            "-vf",
            "scale=864:486:flags=lanczos,palettegen=stats_mode=full:max_colors=256",
            "-frames:v",
            "1",
            "-update",
            "1",
            str(palette),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(mp4_dst),
            "-i",
            str(palette),
            "-lavfi",
            "scale=864:486:flags=lanczos,mpdecimate=max=0:hi=32:lo=32:frac=1[x];"
            "[x][1:v]paletteuse=dither=none:diff_mode=rectangle",
            "-fps_mode",
            "vfr",
            "-loop",
            "0",
            str(gif_dst),
        ],
        check=True,
    )
    pin_gif_background(gif_dst, COLORS["BG_HEX"])
    print(f"Wrote {mp4_dst} ({mp4_dst.stat().st_size / 1e6:.2f} MB)")
    print(f"Wrote {gif_dst} ({gif_dst.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    repo_docs = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--theme", choices=("both", "light", "dark"), default="both")
    args = parser.parse_args()
    themes = ("dark", "light") if args.theme == "both" else (args.theme,)
    with tempfile.TemporaryDirectory(prefix="osp_manim_") as work_dir:
        for theme in themes:
            render_assets(repo_docs, theme, Path(work_dir) / theme)
