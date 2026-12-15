"""Tests of the figure conventions (core_scripts/figure_style.py and style_lib/)."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from score_plotting.core_scripts import figure_style as fs


@pytest.mark.parametrize(
    ("journal", "width"), [(j, w) for j in fs.WIDTHS for w in fs.WIDTHS[j]]
)
def test_width_styles_match_journal_widths(journal, width):
    fs.use_style(width, journal)
    assert plt.rcParams["figure.figsize"][0] == pytest.approx(fs.WIDTHS[journal][width], abs=1e-3)
    assert plt.rcParams["pdf.fonttype"] == 42
    assert plt.rcParams["font.size"] == 8 and plt.rcParams["legend.fontsize"] == 7


def test_fonts_follow_the_priority_order():
    fs.use_style()
    assert plt.rcParams["font.sans-serif"] == [
        "Helvetica", "Arial", "Nimbus Sans", "Liberation Sans",  # AMS and their clones
        "Helvetica Neue", "Noto Serif", "Noto Serif CJK JP",  # CU Boulder
        "Inter", "Roboto",  # CIRES
        "DejaVu Sans"]  # matplotlib's own


def test_style_cycle_matches_line_colors_and_dashes():
    fs.use_style()
    cycle = plt.rcParams["axes.prop_cycle"].by_key()
    assert [c.lstrip("#").upper() for c in cycle["color"]] == [
        c.lstrip("#").upper() for c in fs.LINE_COLORS
    ]
    assert list(map(str, cycle["linestyle"])) == list(map(str, fs.DASHES))
    assert [fs.line_style(i) for i in range(6)] == [
        {"color": c, "ls": d} for c, d in zip(fs.LINE_COLORS, fs.DASHES)
    ]


def test_dark_theme_does_not_leak_into_later_figures():
    fs.use_style(dark=True)
    assert plt.rcParams["axes.facecolor"] == fs.BACKGROUND
    fs.use_style()
    assert plt.rcParams["axes.facecolor"] == "white"


@pytest.mark.parametrize("deficiency", [None, "protanopia", "deuteranopia", "tritanopia"])
def test_line_colors_stay_distinct_with_color_vision_deficiencies(deficiency):
    assert fs.min_color_difference(fs.LINE_COLORS, deficiency) >= 20
    assert fs.min_color_difference([*fs.DARK_LINE_COLORS, fs.BACKGROUND], deficiency) >= 20


def test_line_colors_contrast_with_their_background():
    assert all(fs.contrast_ratio(c) >= 3 for c in fs.LINE_COLORS)
    assert fs.contrast_ratio(fs.CU["gold"]) < 3  # CU Gold: fills only on white
    assert all(fs.contrast_ratio(c, fs.BACKGROUND) >= 3 for c in fs.DARK_LINE_COLORS)


def test_line_styles_stay_distinct_beyond_six_series():
    styles = [tuple(map(str, fs.line_style(i).values())) for i in range(36)]
    assert len(set(styles)) == 36


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("m/s", "m s$^{-1}$"),
        ("W/m^2", "W m$^{-2}$"),
        ("kg/m2/s", "kg m$^{-2}$ s$^{-1}$"),
        ("1/s", "s$^{-1}$"),
        ("percent of qsaturation guess", "%"),
        ("K", "K"),
        ("hPa", "hPa"),
    ],
)
def test_units_use_negative_exponents(text, expected):
    assert fs.units(text) == expected


def test_panel_letters_continue_after_z():
    letters = fs.panel_letters(28)
    assert letters[:3] == ["a", "b", "c"] and letters[25:] == ["z", "aa", "ab"]


def test_colormap_kind_follows_lightness():
    assert fs.colormap_kind(fs.colormap(fs.SEQUENTIAL)) == "sequential"
    assert fs.colormap_kind(fs.colormap(fs.DIVERGING)) == "diverging"
    for cmap in (plt.get_cmap("jet"), fs.colormap("CET_R1"), fs.colormap("CET_I1")):
        with pytest.raises(ValueError, match="lightness"):
            fs.colormap_kind(cmap)


def test_running_mean_text_states_the_window():
    assert fs.running_mean_text(8, 6, 32).startswith(
        "Thick lines are centered 8-day running means of the 6-hourly values, drawn where "
        "all 32 cycles"
    )


def _line_figure(**line):
    fig, ax = fs.subplots(row_height=1.5)
    ax.plot([0, 1], [0, 1], label="series", **line)
    return fig


def test_save_figure_writes_png_and_caption(tmp_path, monkeypatch):
    monkeypatch.delenv("SCORE_FIGURE_FORMATS", raising=False)
    fig = _line_figure()
    fig.suptitle("Operational title")
    caption = fs.Caption(summary="A test figure.", statistics="No statistics.")
    fs.save_figure(fig, tmp_path / "test.png", caption, allow_title=True, statistics=True)
    assert (tmp_path / "test.txt").read_text() == "A test figure. No statistics.\n"
    assert (tmp_path / "test.png").stat().st_size > 0
    assert not (tmp_path / "test.pdf").exists()
    fs.save_figure(fig, tmp_path / "numbered", caption, number=2, allow_title=True)
    assert (tmp_path / "numbered.txt").read_text().startswith("FIG. 2. A test figure.")


def test_save_figure_formats_follow_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("SCORE_FIGURE_FORMATS", "png pdf")
    fs.save_figure(_line_figure(), tmp_path / "both.png", fs.Caption("Test."))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["both.pdf", "both.png", "both.txt"]
    assert (tmp_path / "both.pdf").read_bytes().startswith(b"%PDF")


def test_save_figure_enforces_conventions(tmp_path):
    caption = fs.Caption(summary="Test.")
    with pytest.raises(ValueError, match="width"):
        fs.save_figure(plt.figure(figsize=(5, 3)), tmp_path / "a", caption)
    titled = _line_figure()
    titled.suptitle("Title")
    with pytest.raises(ValueError, match="caption"):
        fs.save_figure(titled, tmp_path / "b", caption)
    with pytest.raises(ValueError, match="statistics"):
        fs.save_figure(_line_figure(), tmp_path / "c", caption, statistics=True)
    with pytest.raises(ValueError, match="0.25 pt"):
        fs.save_figure(_line_figure(lw=0.1), tmp_path / "d", caption)
    with pytest.raises(ValueError, match="CU Gold"):
        fs.save_figure(_line_figure(color=fs.CU["gold"]), tmp_path / "e", caption)
    assert not list(tmp_path.iterdir())


def _mesh_figure(cmap, vmin, vmax, extend=None):
    fig, ax = fs.subplots(row_height=2)
    mesh = ax.pcolormesh(np.linspace(-1, 1, 20).reshape(4, 5), cmap=cmap, vmin=vmin, vmax=vmax)
    if extend:
        fig.colorbar(mesh, ax=ax, extend=extend)
    return fig


@pytest.mark.parametrize(
    ("cmap", "match"), [("jet", "colorCET"), (fs.colormap("CET_R1"), "lightness")]
)
def test_colormaps_must_be_colorcet_and_follow_the_data(tmp_path, cmap, match):
    with pytest.raises(ValueError, match=match):
        fs.save_figure(_mesh_figure(cmap, -1, 1), tmp_path / "x", fs.Caption("Test."))


def test_diverging_colormaps_are_centered_and_mark_clipped_data(tmp_path):
    diverging, caption = fs.colormap(fs.DIVERGING), fs.Caption("Test.")
    with pytest.raises(ValueError, match="centered on zero"):
        fs.save_figure(_mesh_figure(diverging, -0.5, 1, "both"), tmp_path / "x", caption)
    with pytest.raises(ValueError, match="extend='both'"):
        fs.save_figure(_mesh_figure(diverging, -0.5, 0.5, "max"), tmp_path / "x", caption)
    fs.save_figure(_mesh_figure(diverging, -0.5, 0.5, "both"), tmp_path / "x", caption)


def test_colorbar_marks_clipped_data():
    fig, ax = fs.subplots(row_height=2)
    mesh = ax.pcolormesh(np.linspace(0, 2, 20).reshape(4, 5), cmap=fs.colormap(fs.SEQUENTIAL),
                         vmin=0, vmax=1)
    assert fs.colorbar(mesh, ax=ax).extend == "max"


def test_long_series_are_rasterized_in_the_pdf(tmp_path):
    fig, ax = fs.subplots(row_height=1.5)
    x = np.arange(60000)
    (dense,) = ax.plot(x, np.sin(x / 500), lw=fs.MIN_LINEWIDTH)
    (short,) = ax.plot([0, 60000], [0, 0], lw=0.5)
    fs.save_figure(fig, tmp_path / "dense", fs.Caption("Test."), formats="pdf")
    assert dense.get_rasterized() and not short.get_rasterized()
    assert (tmp_path / "dense.pdf").stat().st_size < 1_000_000
