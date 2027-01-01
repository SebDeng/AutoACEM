"""Offscreen tests for the free-tiling workspace system.

Tree operations (split/close/promote), serialize/restore roundtrips, the
keep-alive workspace tabs, and a console end-to-end session against the twin
including ``layout.json`` persistence across two ConsoleWindow lifetimes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtWidgets import QSplitter

from autoacem.config import DataConfig, SiteConfig, TwinBackendConfig
from autoacem.instrument.types import Frame, FrameMetadata, OpticalMode, StagePosition, utc_now
from autoacem.qtui.console import ConsoleWindow
from autoacem.qtui.panels import ImagePanel
from autoacem.qtui.preferences import (
    MAX_PANELS_PER_WORKSPACE,
    MIN_PANELS_PER_WORKSPACE,
    clamp_max_panels,
)
from autoacem.qtui.workspace import Workspace
from autoacem.qtui.workspace_drag import (
    DRAG_THRESHOLD_PX,
    DropZone,
    drop_zone_for,
    indicator_rect,
)
from autoacem.qtui.workspace_tabs import WorkspaceTabs


def _metadata(defocus_m: float = 1e-6) -> FrameMetadata:
    return FrameMetadata(
        acquired_at=utc_now(),
        detector="HAADF",
        optical_mode=OpticalMode.STEM,
        field_of_view_m=64 * 2e-9,
        pixel_size_m=2e-9,
        defocus_m=defocus_m,
        dwell_time_s=5e-7,
        stage=StagePosition(x=0.0, y=0.0, z=0.0, alpha=0.0, beta=0.0),
        is_beam_blanked=False,
    )


def _frame(seed: int = 7, defocus_m: float = 1e-6) -> Frame:
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 4096, size=(32, 32)).astype(np.uint16)
    return Frame(data=data, metadata=_metadata(defocus_m=defocus_m))


def _shape(node: dict) -> object:
    """Structure signature of a layout dict: types and orientations, no sizes."""
    if node["type"] == "panel":
        return "panel"
    return (node["orientation"], tuple(_shape(child) for child in node["children"]))


# ------------------------------------------------------------------- tree ops


def test_split_nests_splitters_and_close_collapses(qtbot) -> None:
    workspace = Workspace(panel_factory=ImagePanel)
    qtbot.addWidget(workspace)

    (p0,) = workspace.panels()
    assert workspace.selected_panel() is p0

    p1 = workspace.split_panel(p0, Qt.Orientation.Horizontal)
    assert workspace.panels() == [p0, p1]
    assert workspace.selected_panel() is p1  # the new tile takes focus
    (h_split,) = workspace.findChildren(QSplitter)
    assert h_split.orientation() == Qt.Orientation.Horizontal

    p2 = workspace.split_panel(p1, Qt.Orientation.Vertical)
    assert workspace.panels() == [p0, p1, p2]
    splitters = workspace.findChildren(QSplitter)
    assert len(splitters) == 2
    v_split = next(s for s in splitters if s is not h_split)
    assert v_split.orientation() == Qt.Orientation.Vertical
    assert v_split.parentWidget() is h_split  # nested, not flattened

    # Closing p1 collapses the vertical splitter: p2 is promoted into the root.
    workspace.close_panel(p1)
    assert workspace.panels() == [p0, p2]
    (only,) = workspace.findChildren(QSplitter)
    assert only is h_split
    assert p2.parentWidget() is h_split

    # Closing the selected panel moves the selection to the first survivor.
    assert workspace.selected_panel() is p2
    workspace.close_panel(p2)
    assert workspace.panels() == [p0]
    assert workspace.selected_panel() is p0
    assert not workspace.findChildren(QSplitter)

    # The last panel silently refuses to close.
    workspace.close_panel(p0)
    assert workspace.panels() == [p0]


def test_panel_chrome_buttons_and_click_selection(qtbot) -> None:
    workspace = Workspace(panel_factory=ImagePanel)
    qtbot.addWidget(workspace)
    workspace.resize(400, 300)
    workspace.show()
    qtbot.waitExposed(workspace)

    (p0,) = workspace.panels()
    p0._split_v_button.click()
    assert len(workspace.panels()) == 2
    p1 = workspace.panels()[1]
    assert workspace.selected_panel() is p1

    # Clicking the first panel's content selects it exclusively.
    with qtbot.waitSignal(workspace.selection_changed, timeout=2000):
        qtbot.mouseClick(p0.image_panel, Qt.MouseButton.LeftButton)
    assert workspace.selected_panel() is p0
    assert p0.image_panel.is_selected
    assert not p1.image_panel.is_selected

    # The chrome close button removes the panel it belongs to.
    p1._close_button.click()
    assert workspace.panels() == [p0]


# --------------------------------------------------------------- allocation


def test_allocate_panel_prefers_selected_then_other_empty(qtbot) -> None:
    workspace = Workspace(panel_factory=ImagePanel)
    qtbot.addWidget(workspace)
    p0 = workspace.panels()[0]
    p1 = workspace.split_panel(p0, Qt.Orientation.Horizontal)
    workspace.select(p0)

    # Both empty: the selected panel wins.
    assert workspace.empty_panels() == [p0, p1]
    assert workspace.allocate_panel() is p0

    # Selected panel full: the other empty panel is preferred over splitting,
    # and the allocation neither steals selection nor grows the tree.
    p0.show_key_frames("key-a", [_frame(seed=1)])
    assert workspace.empty_panels() == [p1]
    assert workspace.allocate_panel() is p1
    assert workspace.selected_panel() is p0
    assert len(workspace.panels()) == 2


def test_allocate_panel_splits_largest_along_longer_side(qtbot) -> None:
    workspace = Workspace(panel_factory=ImagePanel)
    qtbot.addWidget(workspace)
    workspace.show()
    qtbot.waitExposed(workspace)
    workspace.resize(600, 300)  # after expose: offscreen may override earlier sizes
    qtbot.waitUntil(lambda: (workspace.width(), workspace.height()) == (600, 300))

    p0 = workspace.panels()[0]
    p1 = workspace.split_panel(p0, Qt.Orientation.Horizontal)
    workspace.layout().activate()  # adding the splitter invalidates the layout lazily
    (splitter,) = workspace.findChildren(QSplitter)
    splitter.setSizes([400, 200])
    qtbot.waitUntil(
        lambda: p0.width() > p1.width() > 0 and p0.height() == workspace.height()
    )

    p0.show_key_frames("key-a", [_frame(seed=1)])
    p1.show_key_frames("key-b", [_frame(seed=2)])
    assert workspace.largest_panel() is p0
    assert p0.width() > p0.height()  # wide panel -> side-by-side tiles expected
    selected = workspace.selected_panel()

    new_panel = workspace.allocate_panel()
    assert new_panel not in (p0, p1)
    assert new_panel.shown_key is None
    assert workspace.selected_panel() is selected  # allocation never selects
    parent = new_panel.parentWidget()
    assert isinstance(parent, QSplitter)
    assert parent.orientation() == Qt.Orientation.Horizontal
    assert parent.indexOf(p0) != -1  # the largest panel was the one split


def test_allocate_panel_splits_vertically_when_taller_than_wide(qtbot) -> None:
    workspace = Workspace(panel_factory=ImagePanel)
    qtbot.addWidget(workspace)
    workspace.show()
    qtbot.waitExposed(workspace)
    workspace.resize(300, 600)  # after expose: offscreen may override earlier sizes
    qtbot.waitUntil(lambda: (workspace.width(), workspace.height()) == (300, 600))

    (p0,) = workspace.panels()
    qtbot.waitUntil(lambda: p0.height() > p0.width() > 0)
    p0.show_key_frames("key-a", [_frame(seed=1)])

    new_panel = workspace.allocate_panel()
    parent = new_panel.parentWidget()
    assert isinstance(parent, QSplitter)
    assert parent.orientation() == Qt.Orientation.Vertical
    assert workspace.panels() == [p0, new_panel]
    assert workspace.selected_panel() is p0  # selection restored after the split


def test_allocate_panel_at_cap_refuses_instead_of_clobbering(qtbot) -> None:
    """A full workspace reports None; it never recycles a panel showing data."""
    workspace = Workspace(panel_factory=ImagePanel, max_panels=3)
    qtbot.addWidget(workspace)
    p0 = workspace.panels()[0]
    p1 = workspace.split_panel(p0, Qt.Orientation.Horizontal)
    p2 = workspace.split_panel(p1, Qt.Orientation.Vertical)

    p1.show_key_frames("key-b", [_frame(seed=2)])
    p0.show_key_frames("key-a", [_frame(seed=1)])
    p2.show_key_frames("key-c", [_frame(seed=3)])
    workspace.select(p2)

    assert workspace.is_full() is True
    assert workspace.allocate_panel() is None
    assert len(workspace.panels()) == 3
    # Every panel still holds exactly what it held before.
    assert [p.shown_key for p in (p0, p1, p2)] == ["key-a", "key-b", "key-c"]

    # A sole full panel is equally inviolable: it is not overwritten.
    solo = Workspace(panel_factory=ImagePanel, max_panels=1)
    qtbot.addWidget(solo)
    (only,) = solo.panels()
    only.show_key_frames("key-solo", [_frame(seed=5)])
    assert solo.allocate_panel() is None
    assert only.shown_key == "key-solo"


def test_allocate_panel_reuses_empty_panels_before_reporting_full(qtbot) -> None:
    workspace = Workspace(panel_factory=ImagePanel, max_panels=2)
    qtbot.addWidget(workspace)
    p0 = workspace.panels()[0]
    p1 = workspace.split_panel(p0, Qt.Orientation.Horizontal)
    p0.show_key_frames("key-a", [_frame(seed=1)])
    workspace.select(p0)

    # p1 is empty: an empty tile is always preferred over reporting full.
    assert workspace.is_full() is False
    assert workspace.allocate_panel() is p1


# ------------------------------------------------------------------ overflow


def _fill(workspace: Workspace, count: int) -> list:
    """Split to ``count`` tiles and show data in every one."""
    while len(workspace.panels()) < count:
        workspace.split_panel(workspace.largest_panel(), Qt.Orientation.Horizontal)
    panels = workspace.panels()
    for i, panel in enumerate(panels):
        panel.show_key_frames(f"key-{i}", [_frame(seed=i)])
    return panels


def test_full_workspace_overflows_into_a_new_tab(qtbot) -> None:
    """The whole point: running out of tiles opens a tab, it never overwrites."""
    tabs = WorkspaceTabs(panel_factory=ImagePanel, max_panels=3)
    qtbot.addWidget(tabs)
    first = tabs.current_workspace()
    filled = _fill(first, 3)
    before = [panel.shown_key for panel in filled]

    workspace, panel = tabs.allocate_panel()

    assert workspace is not first  # a fresh workspace took the overflow
    assert panel.shown_key is None
    assert len(tabs.workspaces()) == 2
    assert tabs.current_workspace() is workspace  # the operator sees where it went
    # The full workspace is untouched — no key was recycled away.
    assert [p.shown_key for p in first.panels()] == before


def test_allocation_stays_in_the_current_workspace_while_it_has_room(qtbot) -> None:
    tabs = WorkspaceTabs(panel_factory=ImagePanel, max_panels=4)
    qtbot.addWidget(tabs)
    first = tabs.current_workspace()
    _fill(first, 2)

    workspace, panel = tabs.allocate_panel()

    assert workspace is first
    assert len(tabs.workspaces()) == 1
    assert panel in first.panels()


def test_allocate_panel_honours_the_preferred_workspace(qtbot) -> None:
    """Multi-key results put their second panel beside the first, not wherever."""
    tabs = WorkspaceTabs(panel_factory=ImagePanel, max_panels=4)
    qtbot.addWidget(tabs)
    first = tabs.current_workspace()
    second = tabs.add_workspace()
    assert tabs.current_workspace() is second

    workspace, panel = tabs.allocate_panel(prefer=first)

    assert workspace is first
    assert panel in first.panels()


def test_set_max_panels_reaches_existing_workspaces(qtbot) -> None:
    tabs = WorkspaceTabs(panel_factory=ImagePanel, max_panels=4)
    qtbot.addWidget(tabs)
    first = tabs.current_workspace()
    second = tabs.add_workspace()

    tabs.set_max_panels(2)

    assert tabs.max_panels == 2
    assert first.max_panels == 2
    assert second.max_panels == 2


def test_lowering_the_cap_never_closes_tiles_already_open(qtbot) -> None:
    """A workspace over the new cap keeps its tiles; it just reports itself full."""
    tabs = WorkspaceTabs(panel_factory=ImagePanel, max_panels=4)
    qtbot.addWidget(tabs)
    workspace = tabs.current_workspace()
    _fill(workspace, 4)

    tabs.set_max_panels(2)

    assert len(workspace.panels()) == 4
    assert workspace.is_full() is True
    assert workspace.allocate_panel() is None


def test_clamp_max_panels_keeps_the_preference_sane() -> None:
    assert clamp_max_panels(0) == MIN_PANELS_PER_WORKSPACE
    assert clamp_max_panels(-5) == MIN_PANELS_PER_WORKSPACE
    assert clamp_max_panels(9999) == MAX_PANELS_PER_WORKSPACE
    assert clamp_max_panels(6) == 6


# ----------------------------------------------------------- drop geometry


@pytest.mark.parametrize(
    ("point", "expected"),
    [
        ((5, 50), DropZone.LEFT),
        ((95, 50), DropZone.RIGHT),
        ((50, 5), DropZone.TOP),
        ((50, 95), DropZone.BOTTOM),
        ((50, 50), DropZone.CENTER),
        ((40, 60), DropZone.CENTER),
    ],
)
def test_drop_zone_for_maps_position_to_zone(point, expected) -> None:
    rect = QRect(0, 0, 100, 100)
    assert drop_zone_for(rect, QPoint(*point)) is expected


def test_drop_zone_is_relative_to_the_rect_origin() -> None:
    """Zones follow the panel, not the workspace: an offset rect maps the same."""
    rect = QRect(200, 300, 100, 100)
    assert drop_zone_for(rect, QPoint(205, 350)) is DropZone.LEFT
    assert drop_zone_for(rect, QPoint(250, 350)) is DropZone.CENTER


def test_indicator_rect_is_a_half_for_edges_and_the_whole_target_for_center() -> None:
    rect = QRect(0, 0, 100, 80)
    assert indicator_rect(rect, DropZone.LEFT) == QRect(0, 0, 50, 80)
    assert indicator_rect(rect, DropZone.RIGHT) == QRect(50, 0, 50, 80)
    assert indicator_rect(rect, DropZone.TOP) == QRect(0, 0, 100, 40)
    assert indicator_rect(rect, DropZone.BOTTOM) == QRect(0, 40, 100, 40)
    assert indicator_rect(rect, DropZone.CENTER) == rect


# ------------------------------------------------------------ drag retiling


def test_move_panel_to_an_edge_reorders_the_tree(qtbot) -> None:
    workspace = Workspace(panel_factory=ImagePanel)
    qtbot.addWidget(workspace)
    p0 = workspace.panels()[0]
    p1 = workspace.split_panel(p0, Qt.Orientation.Horizontal)
    p2 = workspace.split_panel(p1, Qt.Orientation.Vertical)
    assert workspace.panels() == [p0, p1, p2]

    workspace.move_panel(p2, p0, DropZone.LEFT)

    # p2 now sits before p0 in visual order, and no tile was lost or added.
    assert workspace.panels() == [p2, p0, p1]


def test_move_panel_right_puts_the_panel_after_the_target(qtbot) -> None:
    workspace = Workspace(panel_factory=ImagePanel)
    qtbot.addWidget(workspace)
    p0 = workspace.panels()[0]
    p1 = workspace.split_panel(p0, Qt.Orientation.Horizontal)
    p2 = workspace.split_panel(p1, Qt.Orientation.Vertical)

    workspace.move_panel(p0, p2, DropZone.RIGHT)

    assert workspace.panels() == [p1, p2, p0]


def test_move_panel_keeps_the_tree_gapless_and_gains_no_degenerate_splitters(qtbot) -> None:
    workspace = Workspace(panel_factory=ImagePanel)
    qtbot.addWidget(workspace)
    p0 = workspace.panels()[0]
    p1 = workspace.split_panel(p0, Qt.Orientation.Horizontal)
    p2 = workspace.split_panel(p1, Qt.Orientation.Vertical)

    workspace.move_panel(p1, p0, DropZone.BOTTOM)

    assert set(workspace.panels()) == {p0, p1, p2}  # same tiles, new arrangement
    # Every splitter in the tree holds at least two children: dense by
    # construction, which is what makes the drop read as magnetic.
    for splitter in workspace.findChildren(QSplitter):
        assert splitter.count() >= 2


def test_move_panel_preserves_what_the_panel_was_showing(qtbot) -> None:
    """Drag reparents the widget; it must never rebuild and lose the image."""
    workspace = Workspace(panel_factory=ImagePanel)
    qtbot.addWidget(workspace)
    p0 = workspace.panels()[0]
    p1 = workspace.split_panel(p0, Qt.Orientation.Horizontal)
    p1.show_key_frames("carried-key", [_frame(seed=7)])
    image_panel = p1.image_panel

    workspace.move_panel(p1, p0, DropZone.TOP)

    assert p1.shown_key == "carried-key"
    assert p1.image_panel is image_panel  # same widget, not a fresh one
    assert p1 in workspace.panels()


def test_move_panel_center_swaps_the_two_panels(qtbot) -> None:
    workspace = Workspace(panel_factory=ImagePanel)
    qtbot.addWidget(workspace)
    p0 = workspace.panels()[0]
    p1 = workspace.split_panel(p0, Qt.Orientation.Horizontal)
    p2 = workspace.split_panel(p1, Qt.Orientation.Vertical)
    p0.show_key_frames("key-0", [_frame(seed=1)])
    p2.show_key_frames("key-2", [_frame(seed=2)])

    workspace.move_panel(p0, p2, DropZone.CENTER)

    assert workspace.panels() == [p2, p1, p0]
    assert p0.shown_key == "key-0"  # contents ride along with the widgets
    assert p2.shown_key == "key-2"


def test_move_panel_onto_itself_is_a_no_op(qtbot) -> None:
    workspace = Workspace(panel_factory=ImagePanel)
    qtbot.addWidget(workspace)
    p0 = workspace.panels()[0]
    p1 = workspace.split_panel(p0, Qt.Orientation.Horizontal)

    workspace.move_panel(p1, p1, DropZone.LEFT)

    assert workspace.panels() == [p0, p1]


def test_drag_cycle_retiles_on_release(qtbot) -> None:
    workspace = Workspace(panel_factory=ImagePanel)
    qtbot.addWidget(workspace)
    workspace.resize(400, 200)
    workspace.show()
    qtbot.waitExposed(workspace)
    p0 = workspace.panels()[0]
    p1 = workspace.split_panel(p0, Qt.Orientation.Horizontal)
    assert workspace.panels() == [p0, p1]

    # Lift p1 and drop it on p0's left edge band.
    assert workspace.begin_drag(p1, workspace.mapToGlobal(QPoint(300, 100))) is True
    target_rect = workspace.panel_rect(p0)
    landing = QPoint(target_rect.x() + 4, target_rect.y() + target_rect.height() // 2)
    workspace.update_drag(workspace.mapToGlobal(landing))
    workspace.finish_drag(workspace.mapToGlobal(landing))

    assert workspace.panels() == [p1, p0]
    assert workspace.selected_panel() is p1  # the dropped tile takes selection


def test_nothing_in_the_title_bar_steals_the_press_that_starts_a_drag(qtbot) -> None:
    """The caption label must not be the hit-test winner.

    Qt gives the implicit mouse grab to the topmost *child* under the cursor.
    The caption spans nearly the whole bar, so it would take the grab and every
    subsequent move would go to it: the bar's handler would never see the drag,
    and panels could not be dragged at all in the real window. Tests that deliver
    events straight to the bar cannot see this; hit-testing can.
    """
    workspace = Workspace(panel_factory=ImagePanel)
    qtbot.addWidget(workspace)
    workspace.resize(600, 300)
    workspace.show()
    qtbot.waitExposed(workspace)
    panel = workspace.panels()[0]
    panel.show_key_frames("a-long-caption-key-that-fills-the-bar", [_frame(seed=1)])
    bar = panel._title_bar

    caption = panel._caption.geometry()
    assert caption.width() > bar.width() // 2  # the caption really does span the bar
    for x in (caption.x() + 2, caption.center().x(), caption.right() - 2):
        assert bar.childAt(QPoint(x, bar.height() // 2)) is None, (
            f"a child widget is hit-testable at x={x}; it will steal the drag press"
        )


def test_title_bar_click_selects_the_panel(qtbot) -> None:
    workspace = Workspace(panel_factory=ImagePanel)
    qtbot.addWidget(workspace)
    workspace.resize(400, 200)
    workspace.show()
    qtbot.waitExposed(workspace)
    p0 = workspace.panels()[0]
    p1 = workspace.split_panel(p0, Qt.Orientation.Horizontal)
    workspace.select(p1)

    qtbot.mousePress(p0._title_bar, Qt.MouseButton.LeftButton, pos=QPoint(20, 13))
    qtbot.mouseRelease(p0._title_bar, Qt.MouseButton.LeftButton, pos=QPoint(20, 13))

    assert workspace.selected_panel() is p0


def test_title_bar_click_alone_never_starts_a_drag(qtbot) -> None:
    """Press and release without travel stays a plain selection click."""
    workspace = Workspace(panel_factory=ImagePanel)
    qtbot.addWidget(workspace)
    workspace.resize(400, 200)
    workspace.show()
    qtbot.waitExposed(workspace)
    p0 = workspace.panels()[0]
    p1 = workspace.split_panel(p0, Qt.Orientation.Horizontal)

    started: list = []
    p1.drag_started.connect(lambda panel, _pos: started.append(panel))

    bar = p1._title_bar
    qtbot.mousePress(bar, Qt.MouseButton.LeftButton, pos=QPoint(10, 10))
    qtbot.mouseRelease(bar, Qt.MouseButton.LeftButton, pos=QPoint(10, 10))

    assert started == []
    assert workspace.panels() == [p0, p1]


def test_title_bar_press_and_travel_promotes_to_a_drag(qtbot) -> None:
    """Past the threshold the event filter emits drag_started exactly once."""
    workspace = Workspace(panel_factory=ImagePanel)
    qtbot.addWidget(workspace)
    workspace.resize(400, 200)
    workspace.show()
    qtbot.waitExposed(workspace)
    p0 = workspace.panels()[0]
    p1 = workspace.split_panel(p0, Qt.Orientation.Horizontal)

    started: list = []
    moved: list = []
    p1.drag_started.connect(lambda panel, _pos: started.append(panel))
    p1.drag_moved.connect(moved.append)

    bar = p1._title_bar
    qtbot.mousePress(bar, Qt.MouseButton.LeftButton, pos=QPoint(10, 10))
    travel = DRAG_THRESHOLD_PX + 4
    qtbot.mouseMove(bar, QPoint(10 + travel, 10))
    qtbot.mouseMove(bar, QPoint(10 + travel * 2, 10))

    assert started == [p1]  # promoted once, not on every move
    assert len(moved) >= 2

    qtbot.mouseRelease(bar, Qt.MouseButton.LeftButton, pos=QPoint(10 + travel * 2, 10))
    assert workspace._drag_panel is None  # drag state cleared on release


def test_drag_is_refused_when_there_is_nothing_to_drop_onto(qtbot) -> None:
    workspace = Workspace(panel_factory=ImagePanel)
    qtbot.addWidget(workspace)
    (only,) = workspace.panels()
    assert workspace.begin_drag(only, QPoint(0, 0)) is False


def test_dropping_outside_every_panel_leaves_the_layout_alone(qtbot) -> None:
    workspace = Workspace(panel_factory=ImagePanel)
    qtbot.addWidget(workspace)
    workspace.resize(400, 200)
    workspace.show()
    qtbot.waitExposed(workspace)
    p0 = workspace.panels()[0]
    p1 = workspace.split_panel(p0, Qt.Orientation.Horizontal)

    workspace.begin_drag(p1, workspace.mapToGlobal(QPoint(300, 100)))
    outside = workspace.mapToGlobal(QPoint(-500, -500))
    workspace.update_drag(outside)
    workspace.finish_drag(outside)

    assert workspace.panels() == [p0, p1]


# -------------------------------------------------------- serialize / restore


def test_serialize_restore_roundtrip_with_recording_loader(qtbot) -> None:
    workspace = Workspace(panel_factory=ImagePanel)
    qtbot.addWidget(workspace)

    p0 = workspace.panels()[0]
    p1 = workspace.split_panel(p0, Qt.Orientation.Horizontal)
    workspace.split_panel(p1, Qt.Orientation.Vertical)

    p0.show_key_frames("key-a", [_frame(seed=1)])
    series = [_frame(seed=10 + i, defocus_m=(i + 1) * 1e-6) for i in range(3)]
    p1.show_key_frames("key-b", series, index=2)
    p1.apply_display_state({"colormap": "viridis", "autoscale": False})

    layout = workspace.serialize()
    assert layout["type"] == "split"
    assert layout["orientation"] == "h"
    assert layout["children"][0]["type"] == "panel"
    assert layout["children"][1]["orientation"] == "v"

    restored = Workspace(panel_factory=ImagePanel)
    qtbot.addWidget(restored)
    recorded: list[dict] = []

    def loader(state: dict, panel) -> None:
        recorded.append(state)
        panel.apply_display_state(state)

    restored.restore_layout(layout, loader)

    assert _shape(restored.serialize()) == _shape(layout)
    assert len(recorded) == 3  # exactly one loader call per panel
    assert [state["key"] for state in recorded] == ["key-a", "key-b", None]
    assert recorded[1]["frame_index"] == 2
    assert recorded[1]["colormap"] == "viridis"
    assert recorded[1]["autoscale"] is False
    middle = restored.panels()[1]
    assert middle.image_panel.colormap_name == "viridis"
    assert middle.image_panel.autoscale is False
    assert restored.selected_panel() is restored.panels()[0]


def test_restore_survives_loader_failures(qtbot) -> None:
    workspace = Workspace(panel_factory=ImagePanel)
    qtbot.addWidget(workspace)
    workspace.split_panel(workspace.panels()[0], Qt.Orientation.Vertical)
    layout = workspace.serialize()

    restored = Workspace(panel_factory=ImagePanel)
    qtbot.addWidget(restored)
    calls = 0

    def bad_loader(state: dict, panel) -> None:
        nonlocal calls
        calls += 1
        raise RuntimeError("stored key is gone")

    restored.restore_layout(layout, bad_loader)  # must not raise
    assert calls == 2
    assert len(restored.panels()) == 2
    assert _shape(restored.serialize()) == _shape(layout)


# ----------------------------------------------------------------------- tabs


def test_tabs_keep_alive_switch_rename_close(qtbot) -> None:
    tabs = WorkspaceTabs(panel_factory=ImagePanel)
    qtbot.addWidget(tabs)

    ws1 = tabs.current_workspace()
    assert isinstance(ws1, Workspace)
    assert tabs.workspaces()[0][0] == "Workspace 1"
    ws1_panels = ws1.panels()

    with qtbot.waitSignal(tabs.current_changed, timeout=2000):
        ws2 = tabs.add_workspace()
    assert tabs.current_workspace() is ws2
    assert [name for name, _ws in tabs.workspaces()] == ["Workspace 1", "Workspace 2"]

    # Switching back is a page flip: same instance, tree untouched.
    with qtbot.waitSignal(tabs.current_changed, timeout=2000):
        tabs.set_current_index(0)
    assert tabs.current_workspace() is ws1
    assert ws1.panels() == ws1_panels

    tabs.rename_workspace(0, "Maps")
    assert tabs.workspaces()[0][0] == "Maps"

    data = tabs.serialize()
    assert data["current"] == 0
    assert [entry["name"] for entry in data["workspaces"]] == ["Maps", "Workspace 2"]

    tabs.close_workspace(1)
    assert len(tabs.workspaces()) == 1
    tabs.close_workspace(0)  # the last workspace cannot be closed
    assert len(tabs.workspaces()) == 1
    assert tabs.current_workspace() is ws1


def test_tabs_restore_rebuilds_the_whole_set(qtbot) -> None:
    tabs = WorkspaceTabs(panel_factory=ImagePanel)
    qtbot.addWidget(tabs)
    ws1 = tabs.current_workspace()
    ws1.split_panel(ws1.panels()[0], Qt.Orientation.Horizontal)
    tabs.add_workspace("Survey")
    data = tabs.serialize()

    fresh = WorkspaceTabs(panel_factory=ImagePanel)
    qtbot.addWidget(fresh)
    fresh.restore(data, lambda state, panel: None)
    names = [name for name, _ws in fresh.workspaces()]
    assert names == ["Workspace 1", "Survey"]
    assert len(fresh.workspaces()[0][1].panels()) == 2
    assert fresh.current_workspace() is fresh.workspaces()[1][1]

    with pytest.raises(ValueError):
        fresh.restore({"current": 0, "workspaces": []}, lambda state, panel: None)


# ------------------------------------------------------------- console (e2e)


def _twin_config(tmp_path: Path) -> SiteConfig:
    return SiteConfig(
        name="workspace-twin",
        backend=TwinBackendConfig(seed=3, particle_count=60),
        data=DataConfig(root=tmp_path / "outputs"),
    )


def test_console_workspace_end_to_end_with_session(qtbot, tmp_path: Path) -> None:
    config = _twin_config(tmp_path)
    window = ConsoleWindow(config)
    qtbot.addWidget(window)

    # Default session: one workspace, one panel split into two.
    workspace = window._workspace_tabs.current_workspace()
    assert len(window._workspace_tabs.workspaces()) == 1
    assert len(workspace.panels()) == 2

    window._start_run("single_haadf", {"size_px": 64, "dwell_time_s": 2e-7})
    assert window._active_run_id is not None
    qtbot.waitUntil(lambda: window._active_run_id is None, timeout=30000)

    selected = workspace.selected_panel()
    shown_key = selected.shown_key
    assert shown_key is not None and shown_key.startswith("single-haadf")
    assert selected.image_panel._image_item.image is not None
    shown_data = np.array(selected.image_panel._image_item.image)

    # Split via the Ctrl+H action handler, then close the new tile again.
    window._split_h_action.trigger()
    assert len(workspace.panels()) == 3
    window._close_panel_action.trigger()  # the fresh tile is the selected one
    assert len(workspace.panels()) == 2
    assert workspace.selected_panel().shown_key == shown_key

    window.close()
    layout_path = config.data.root / "layout.json"
    assert layout_path.is_file()

    # A second console on the same config restores layout, key, and data.
    window2 = ConsoleWindow(config)
    qtbot.addWidget(window2)
    workspace2 = window2._workspace_tabs.current_workspace()
    assert len(workspace2.panels()) == 2
    restored = [panel for panel in workspace2.panels() if panel.shown_key == shown_key]
    assert len(restored) == 1
    np.testing.assert_array_equal(
        np.array(restored[0].image_panel._image_item.image), shown_data
    )
    window2.close()


def _run_and_wait(qtbot, window: ConsoleWindow, recipe: str, params: dict) -> None:
    window._start_run(recipe, params)
    assert window._active_run_id is not None  # the run really started
    qtbot.waitUntil(lambda: window._active_run_id is None, timeout=30000)


def test_console_new_results_never_overwrite_shown_panels(qtbot, tmp_path: Path) -> None:
    """A finished run claims an empty or freshly split panel, never shown data."""
    config = _twin_config(tmp_path)
    window = ConsoleWindow(config)
    qtbot.addWidget(window)
    workspace = window._workspace_tabs.current_workspace()
    p0, p1 = workspace.panels()
    assert workspace.selected_panel() is p0

    haadf = {"size_px": 64, "dwell_time_s": 2e-7}

    # Run 1 lands on the selected empty panel.
    _run_and_wait(qtbot, window, "single_haadf", haadf)
    key1 = p0.shown_key
    assert key1 is not None and key1.startswith("single-haadf")
    data1 = np.array(p0.image_panel._image_item.image)

    # Run 2 takes the other empty panel; run 1's frame stays untouched.
    _run_and_wait(qtbot, window, "single_haadf", haadf)
    key2 = p1.shown_key
    assert key2 is not None and key2 != key1
    assert workspace.selected_panel() is p1
    assert p0.shown_key == key1
    np.testing.assert_array_equal(np.array(p0.image_panel._image_item.image), data1)

    # Run 3: no empty panel left -> the workspace grows a third tile.
    _run_and_wait(qtbot, window, "single_haadf", haadf)
    panels = workspace.panels()
    assert len(panels) == 3
    assert p0.shown_key == key1
    assert p1.shown_key == key2
    (p2,) = [panel for panel in panels if panel not in (p0, p1)]
    assert p2.shown_key is not None and p2.shown_key not in (key1, key2)
    assert workspace.selected_panel() is p2
    window.close()


def test_console_multi_key_run_allocates_a_second_panel(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    """A multi-key run: composite on the pre-allocated panel, first key beside
    it, no overwrites. grid_atlas normally runs in map mode (its own workspace,
    live-stitched map — covered in test_qtui); map_mode is switched off here to
    keep the multi-key allocation path itself pinned."""
    from autoacem.recipes import GridAtlas

    monkeypatch.setattr(GridAtlas, "map_mode", False)
    config = _twin_config(tmp_path)
    window = ConsoleWindow(config)
    qtbot.addWidget(window)
    workspace = window._workspace_tabs.current_workspace()
    p0, p1 = workspace.panels()

    haadf = {"size_px": 64, "dwell_time_s": 2e-7}
    _run_and_wait(qtbot, window, "single_haadf", haadf)  # fills p0
    _run_and_wait(qtbot, window, "single_haadf", haadf)  # fills p1
    key0, key1 = p0.shown_key, p1.shown_key
    assert key0 is not None and key1 is not None
    data0 = np.array(p0.image_panel._image_item.image)
    data1 = np.array(p1.image_panel._image_item.image)

    _run_and_wait(
        qtbot,
        window,
        "grid_atlas",
        {"rows": 2, "cols": 2, "size_px": 64, "dwell_time_s": 2e-7},
    )

    panels = workspace.panels()
    assert len(panels) == 4  # two new tiles were split off, nothing reused
    map_panel = workspace.selected_panel()
    assert map_panel not in (p0, p1)
    assert map_panel.shown_key is not None
    assert map_panel.shown_key.startswith("atlas-map")
    (tiles_panel,) = [
        panel
        for panel in panels
        if panel.shown_key and panel.shown_key.startswith("atlas-tiles")
    ]
    assert tiles_panel not in (p0, p1, map_panel)

    # The single-frame panels kept both their keys and their pixels.
    assert p0.shown_key == key0
    assert p1.shown_key == key1
    np.testing.assert_array_equal(np.array(p0.image_panel._image_item.image), data0)
    np.testing.assert_array_equal(np.array(p1.image_panel._image_item.image), data1)
    window.close()
