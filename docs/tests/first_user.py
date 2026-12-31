"""Evaluate one five-person documentation study. Store observations outside the site."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

LIMITS = {"cube": 600, "reset": 900, "walk": 900}


def assess(rows):
    participants = defaultdict(set)
    passed = Counter()
    stops = Counter()
    for row in rows:
        user, task = row["participant"].strip(), row["task"]
        if not user or task not in LIMITS or task in participants[user]:
            raise ValueError("Expected one row per participant and task")
        participants[user].add(task)
        try:
            seconds = int(row["seconds"])
        except (TypeError, ValueError):
            raise ValueError(f"{user} / {task} needs elapsed seconds") from None
        result = row["result"]
        if result not in {"unaided", "assisted", "failed"} or seconds <= 0:
            raise ValueError("Record elapsed seconds and an observed result")
        if result == "unaided" and seconds <= LIMITS[task]:
            passed[task] += 1
        if step := row["stuck_at"].strip():
            stops[task, step] += 1
    if len(participants) != 5 or any(
        tasks != LIMITS.keys() for tasks in participants.values()
    ):
        raise ValueError("Need five new participants, each with all three tasks")
    counts = {task: passed[task] for task in LIMITS}
    repeated = sorted(key for key, count in stops.items() if count >= 2)
    return counts, repeated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    args = parser.parse_args()
    with args.observations.open(encoding="utf-8-sig", newline="") as stream:
        try:
            counts, repeated = assess(csv.DictReader(stream))
        except ValueError as error:
            parser.error(str(error))
    for task, count in counts.items():
        print(f"{task} {count}/5 unaided within {LIMITS[task]} seconds")
    for task, step in repeated:
        print(f"Repeat obstruction in {task} at {step}")
    if repeated or min(counts.values()) < 4:
        raise SystemExit(
            "Revise the affected instructions and retest with new participants"
        )


if __name__ == "__main__":
    main()
