"""Compare saved historical outputs to human labels. Never calls a model."""
import argparse
import json
from pathlib import Path


def payload(value):
    return value.get("grouping_summary", value.get("result_payload", value))


def visits(value):
    return {(tuple(sorted(map(int, group["entry"]))), tuple(sorted(map(int, group["exit"]))))
            for group in payload(value).get("groups", []) if group.get("entry") and group.get("exit")}


def measure(expected, actual):
    truth, predicted = visits(expected), visits(actual)
    correct = truth & predicted
    owners = {}
    for group in truth:
        for i in (*group[0], *group[1]):
            owners[i] = owners.get(i, 0) + 1
    shared_truth = {group for group in truth if any(owners[i] > 1 for i in (*group[0], *group[1]))}
    signals = {int(row["trigger_id"]) for row in expected.get("triggers", [])
               if row.get("phone_entry_id") is not None or row.get("credit_card_entry_id") is not None}
    missing_signal_truth = {group for group in truth if group[0][0] not in signals} if "triggers" in expected else set()
    result = payload(actual)
    ids = {i for group in truth for i in (*group[0], *group[1])}
    unresolved = set(result.get("open_entries", []) + result.get("unknown", []))
    return {"expected_groups": len(truth), "predicted_groups": len(predicted), "correct_groups": len(correct),
            "incorrect_groups": len(predicted - truth), "missing_groups": len(truth - predicted),
            "correct_grouping_rate": len(correct) / len(truth) if truth else None,
            "incorrect_grouping_rate": len(predicted - truth) / len(predicted) if predicted else None,
            "unresolved_trigger_rate": len(unresolved & ids) / len(ids) if ids else None,
            "shared_trigger_recovery_rate": len(correct & shared_truth) / len(shared_truth) if shared_truth else None,
            "missing_signal_recovery_rate": len(correct & missing_signal_truth) / len(missing_signal_truth) if missing_signal_truth else None,
            "measured_usage": (result.get("diagnostics") or {}).get("totals"),
            "note": "Exact human-labeled visit memberships. Missing legacy usage stays null; no cost or accuracy savings are inferred."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("expected", "legacy", "redesigned"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    read = lambda name: json.loads(Path(getattr(args, name)).read_text())
    expected = read("expected")
    print(json.dumps({name: measure(expected, read(name)) for name in ("legacy", "redesigned")}, indent=2))


if __name__ == "__main__":
    main()
