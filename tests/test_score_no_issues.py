import pandas as pd

from prime_cost.quality.validation import score


def test_dataset_without_issues_scores_100():
    """A dataset with no issues must score 100 (pandas 3 summed an empty string column to '')."""
    issues = pd.DataFrame({"dataset": ["tickets"], "record_id": ["1"], "severity": ["CRITICAL"]})
    result = score({"tickets": 10, "waste_log": 5}, issues)
    assert result["by_dataset"]["waste_log"] == 100.0
    assert result["by_dataset"]["tickets"] < 100.0
