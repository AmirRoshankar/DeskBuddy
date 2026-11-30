import tkinter as tk

import pytest

from deskbuddy.ui.layout import build


@pytest.mark.parametrize("connected", [False, True])
def test_home_controls_remain_visible_at_small_window_size(connected):
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    try:
        root.withdraw()
        build(
            root,
            initial_status="",
            controls=connected,
            calibration_mode=False,
            on_go=lambda: None,
            on_stop=lambda: None,
            on_recalibrate=lambda: None,
            task_mode="can_discard",
        )
        root.geometry("1000x680")
        root.update_idletasks()

        def children(widget):
            for child in widget.winfo_children():
                yield child
                yield from children(child)

        buttons = {
            w.cget("text"): w
            for w in children(root)
            if isinstance(w, tk.Button) and w.cget("text") in ("Home", "Set home")
        }
        assert set(buttons) == {"Home", "Set home"}
        for button in buttons.values():
            assert button.winfo_y() < 100
            assert button.cget("state") == ("normal" if connected else "disabled")
        assert any(isinstance(w, tk.Scrollbar) for w in children(root))
    finally:
        root.destroy()
