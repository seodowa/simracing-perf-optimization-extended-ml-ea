import json
import os
import shutil

import pytest
from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABS = ["Test metrics", "Rollout summary", "Lap-time pairs", "Target comparison",
        "Plausibility", "Coaching targets"]


def page():
    os.chdir(ROOT)
    at = AppTest.from_file(os.path.join(ROOT, "home_page.py"), default_timeout=60).run()
    assert not at.exception
    return at


def walk(node):
    yield node
    for child in getattr(node, "children", {}).values():
        yield from walk(child)


def test_no_banners():
    at = page()
    assert not (at.success or at.warning or at.error or at.info)


def test_setup_card_has_run():
    at = page()
    cards = [b for b in walk(at.main) if type(b).__name__ == "Block"
             and any(type(e).__name__ == "Markdown" and e.value == "###### Setup" for e in walk(b))]
    setup = min(cards, key=lambda b: sum(1 for _ in walk(b)))
    assert setup.proto.flex_container.border
    assert [e.label for e in walk(setup) if type(e).__name__ == "Button"] == ["Run"]


def test_default_run_is_coach_model():
    if not os.path.exists(os.path.join(ROOT, "results", "summary.json")):
        pytest.skip("no results/summary.json")
    at = page()
    assert at.selectbox(key="run").value == "results"


def test_results_tabs_have_readable_names():
    at = page()
    at.selectbox(key="run").set_value("results").run()
    assert not at.exception
    assert [t.label for t in at.tabs] == TABS
    assert not [e for e in at.expander if e.label.endswith(".csv")]


def test_use_model_needs_confirm_and_copies_settings(tmp_path):
    shutil.copy(os.path.join(ROOT, "home_page.py"), tmp_path)
    run = tmp_path / "runs" / "2026-01-01_000000"
    run.mkdir(parents=True)
    summary = json.loads(open(os.path.join(ROOT, "results", "summary.json"), encoding="utf-8").read())
    (run / "summary.json").write_text(json.dumps(summary | {"quick_mode": False}), encoding="utf-8")
    (run / "prototype_bundle.pkl").write_bytes(b"")
    (run / "ui_settings.json").write_text(json.dumps({"args": ["--seeds", "1"]}), encoding="utf-8")
    at = AppTest.from_file(str(tmp_path / "home_page.py"), default_timeout=60).run()
    assert not at.exception
    assert [b.label for b in at.button] == ["Run", "Replace results/"]
    pop = next(b for b in walk(at.main) if type(b).__name__ == "Block"
               and b.proto.WhichOneof("type") == "popover")
    assert pop.proto.popover.label == "Use this run's model for the Coach"
    assert [e.label for e in walk(pop) if type(e).__name__ == "Button"] == ["Replace results/"]
    assert not (tmp_path / "results").exists()
    at.button[1].click().run()
    assert (tmp_path / "results" / "ui_settings.json").exists()
    assert at.toast[0].value.startswith("Copied runs/2026-01-01_000000/ to results/.")
