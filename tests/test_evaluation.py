import csv
import json
from pathlib import Path
import pytest
from so101_drawer.evaluation import FIELDS, score, start_attempt, task_description

ROOT = Path(__file__).resolve().parents[1]


def test_template_is_blank():
    assert score(ROOT / "reports/evaluation.template.csv") == dict(
        layouts=0, attempts=0, successes=0, unresolved=0, success_percent=None
    )


def test_synthetic_nine_and_retake(tmp_path):
    path = tmp_path / "fixture.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for i in range(10):
            w.writerow([f"SYN-{i}", 1, 1, 1, 1, 1, 1, 1, int(i == 0), "", ""])
    assert score(path) == dict(layouts=10, attempts=10, successes=9, unresolved=0, success_percent=90)
    start_attempt(path, "SYN-1", Path("synthetic.txt"))
    assert score(path) == dict(
        layouts=10, attempts=11, successes=9, unresolved=1, success_percent=81.818
    )


@pytest.mark.parametrize("i", range(3, 9))
def test_all_criteria_required(tmp_path, i):
    path = tmp_path / "synthetic.csv"
    row = ["mock", 1, 1, 1, 1, 1, 1, 1, 0, "", ""]
    row[i] = 1 - row[i]
    with path.open("w", newline="") as f:
        csv.writer(f).writerows([FIELDS, row])
    assert score(path)["successes"] == 0
    with path.open("a", newline="") as f:
        csv.writer(f).writerow(row)
    with pytest.raises(ValueError, match="duplicate"):
        score(path)


def test_orders_independent(tmp_path):
    p = tmp_path / "task.json"
    obj = dict(
        assignments={"pen": "alpha", "cap": "beta"},
        placement_order=["cap", "pen"],
        closure_order=["alpha", "beta"],
    )
    p.write_text(json.dumps(obj))
    assert (
        task_description(p)
        == "Place cap in beta, then pen in alpha. Push alpha closed, then push beta closed."
    )
    obj["closure_order"] = ["beta", "beta"]
    p.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        task_description(p)
