"""MME (MOD-136): the study's HTML report."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import optuna
import pytest

from auto_tune_vllm.core.config import StudyConfig
from auto_tune_vllm.reporting import html_report
from tests.core.test_results_table import _study

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "mme_qwen3_8b_l40.yaml"


def _scripts(page: str) -> list[str]:
    return [s for s in re.findall(r"<script>(.*?)</script>", page, flags=re.S) if "Plotly.newPlot" in s]


def test_report_sections_and_numbers(tmp_path):
    path = html_report.write(_study(), tmp_path)
    page = path.read_text()
    assert page.startswith("<!DOCTYPE html>")
    for heading in ("Baseline, starting points and the best settings found", "Trade-off", "All trials"):
        assert heading in page
    assert "trial 3" in page  # best found
    assert "gpu15" in page
    assert "(+50%)" in page  # best's throughput gain against the baseline
    assert "CUDA out of memory" in page  # why the failed trial failed
    assert "broke request_latency_p95" in page


def test_trade_off_front_uses_feasible_search_trials_only():
    points = html_report.trial_points(_study())
    front = html_report.pareto_front(points)
    # Trial 4 is fastest but breaks the p95 limit; trial 3 beats gpu15 (2) on both axes.
    assert front == [3]


def test_hostile_text_is_escaped(tmp_path):
    study = optuna.create_study(direction="maximize", study_name="<b>x</b>")
    trial = study.ask()
    trial.set_user_attr("failure_reason", "</script><script>alert(1)</script>")
    trial.set_user_attr("metrics", {})
    study.tell(trial, 0.0)
    page = html_report.render(study)
    assert "<script>alert(1)" not in page
    assert "&lt;b&gt;x&lt;/b&gt;" in page
    assert "\\u003c/script\\u003e" in page  # inside the embedded JSON


def test_cdn_fallback_without_plotly(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_plotly(name, *args, **kwargs):
        if name.startswith("plotly"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_plotly)
    assert html_report.PLOTLY_CDN in html_report._plotly_script_tag()


def test_confirmation_and_study_sections(tmp_path, monkeypatch):
    from tests.core.test_confirmation import _Backend, _config, _study_with_search
    from auto_tune_vllm.core.study_controller import StudyController

    controller = StudyController(backend=_Backend(), study=optuna.create_study(direction="maximize"), config=_config(3))
    study = _study_with_search(controller)
    controller._run_confirmation()
    monkeypatch.chdir(tmp_path)
    page = html_report.render(study, StudyConfig.from_file(str(EXAMPLE)))
    assert "Confirmation reruns" in page and "(real)" in page
    assert "Qwen/Qwen3-8B" in page and "time_to_first_token_ms_p95 ≤ 2000" in page


def test_empty_study_renders():
    page = html_report.render(optuna.create_study(direction="maximize"))
    assert "No completed baseline or trials yet." in page


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_page_javascript_parses(tmp_path):
    page = html_report.render(_study())
    for i, script in enumerate(_scripts(page)):
        path = tmp_path / f"s{i}.js"
        path.write_text(script)
        check = subprocess.run(["node", "--check", str(path)], capture_output=True, text=True)
        assert check.returncode == 0, check.stderr
