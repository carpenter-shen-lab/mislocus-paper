"""Issue #29: the combined-report builder keeps #28's arguments and only appends NOGFP settings."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_nogfp_reports", ROOT / "analyses/context_only/run_nogfp_reports.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def test_rebase_moves_outputs_and_script_only():
    base = ["/old/python", "-I", "-B", "/elsewhere/pipeline/reports/22_report_clinical.py", "--task", "xgb",
            "--output", "/r28/main/xgb", "--setting", "vit", "GFP", "--completed-input", "vit", "B7", "/scores/vit/GFP/B7"]
    new = M.rebase(base, "/r28/main", "/r29/out", "/new/python")
    assert new[:4] == ["/new/python", "-I", "-B", str(ROOT / "pipeline/reports/22_report_clinical.py")]
    assert new[4:] == ["--task", "xgb", "--output", "/r29/out/xgb", "--setting", "vit", "GFP",
                       "--completed-input", "vit", "B7", "/scores/vit/GFP/B7"]


def test_add_settings_appends_complete_batches(tmp_path):
    for batch in M.BATCHES:
        d = tmp_path / "scores/xgb/vit/NOGFP" / batch
        d.mkdir(parents=True)
        (d / "evaluation.json").write_text("{}")
    cmd = ["py", "s/22_report_clinical.py", "--task", "xgb", "--setting", "vit", "GFP"]
    out = M.add_settings(cmd, [["vit", "NOGFP", str(tmp_path)]])
    assert out[:len(cmd)] == cmd
    assert out[len(cmd):len(cmd) + 3] == ["--setting", "vit", "NOGFP"]
    assert out.count("--completed-input") == len(M.BATCHES)
    with pytest.raises(SystemExit):
        M.add_settings(cmd, [["vit", "GFP", str(tmp_path)]])  # already present
    with pytest.raises(SystemExit):
        M.add_settings(cmd, [["dino_vits16", "NOGFP", str(tmp_path)]])  # no scores
