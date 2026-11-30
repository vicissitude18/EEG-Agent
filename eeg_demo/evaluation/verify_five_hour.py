"""Recompute the five-hour report table on a CPU from the saved case files."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import subprocess
import sys

from eeg_demo.paths import ROOT, read_jsonl


GROUPS = (
    "rule-baseline",
    "r9700-no-kb",
    "r9700-with-kb",
    "4090d-no-kb",
    "4090d-with-kb",
)
COUNT_KEYS = ("tp", "fp", "fn")
METRIC_KEYS = (
    "precision",
    "sensitivity",
    "event_based_f1",
    "fp_per_hour",
    "dice_s_positive_clips",
)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def index_cases(rows, expected, label):
    cases = {row["case"]: row for row in rows}
    require(len(rows) == len(cases) and set(cases) == expected, f"{label}: case IDs differ")
    return cases


def reference_intervals(clip, annotations):
    start = clip["source_start_sec"]
    end = start + clip["duration_sec"]
    return [
        [max(onset, start) - start, min(offset, end) - start]
        for onset, offset in annotations[clip["scenario_id"]]
        if onset < end and offset > start
    ]


def verify(benchmark, evidence):
    source = load_json(ROOT / "sources.json")["EEGAgentBenchmark"]
    checkout = subprocess.run(
        ["git", "-C", str(benchmark), "rev-parse", "HEAD"],
        text=True,
        capture_output=True,
        check=False,
    )
    require(
        checkout.returncode == 0 and checkout.stdout.strip() == source["commit"],
        f"Expected EEGAgentBenchmark at {source['commit']}. Run the repository bootstrap "
        "or pass --benchmark with the path to that checkout.",
    )
    sys.path.insert(0, str(benchmark.resolve()))
    from eeg_agent_bench.evaluators.event_based_f1 import (
        DEFAULT_EVENT_BASED_PARAMETERS,
        metrics_from_event_counts,
        score_event_based_record,
    )
    from eeg_agent_bench.evaluators.seizure_event import temporal_dice

    expected_cases = set(range(1, 16))
    manifest = load_json(evidence / "manifest_v2.json")
    clips = index_cases(manifest["files"], expected_cases, "manifest")
    duration = sum(clip["duration_sec"] for clip in clips.values())
    subjects = len({clip["subject"] for clip in clips.values()})
    require(duration == 18000 and subjects == 12, "Expected five hours across 12 subjects")
    annotations = {
        row["scenario_id"]: row["gold"]["seizure_events"]
        for row in read_jsonl(benchmark / "benchmark/answer_keys/T5.jsonl")
    }
    references = {case: reference_intervals(clip, annotations) for case, clip in clips.items()}
    reference_count = sum(map(len, references.values()))
    require(reference_count == 7, "Expected seven reference events across the 15 clips")

    print(f"{len(clips)} clips, {subjects} subjects, {duration / 3600:g} hours, {reference_count} reference events")
    print(f"{'Group':<16}  TP  FP  FN  Precision   Recall       F1    FP/hour    Dice")
    for group in GROUPS:
        folder = evidence / group
        runs = index_cases(load_json(folder / "runs.json"), expected_cases, group)
        archived = load_json(folder / "score.json")
        per_case = index_cases(archived["cases"], expected_cases, f"{group} archived scores")
        require(
            archived["event_parameters"] == asdict(DEFAULT_EVENT_BASED_PARAMETERS),
            f"{group}: event settings differ",
        )
        require(
            (archived["n"], archived["completed"], archived["subjects"], archived["duration_sec"])
            == (len(clips), len(clips), subjects, duration),
            f"{group}: archived sample totals differ",
        )
        totals = dict.fromkeys(COUNT_KEYS, 0)
        dice = []
        for case, clip in sorted(clips.items()):
            row = runs[case]
            label = f"{group}/case_{case:02d}"
            prediction = load_json(evidence / label / "prediction.json")
            require(row["status"] == "completed" and row["prediction"] == prediction, f"{label}: run differs")
            require(
                (row["subject"], row["duration_sec"]) == (clip["subject"], clip["duration_sec"]),
                f"{label}: sample metadata differs",
            )
            truth = references[case]
            require(per_case[case]["reference_events"] == truth, f"{label}: reference intervals differ")
            events = prediction["seizure_events"]
            scored = score_event_based_record(truth, events, clip["duration_sec"])
            for key in COUNT_KEYS:
                require(scored[key] == per_case[case]["event_metrics"][key], f"{label}: {key} differs")
                totals[key] += scored[key]
            if truth:
                dice.append(temporal_dice(truth, [(event["onset_sec"], event["offset_sec"]) for event in events]))

        for key in COUNT_KEYS:
            require(totals[key] == archived[key], f"{group}: total {key} differs")
        metrics = metrics_from_event_counts(**totals, duration_sec=duration)
        metrics["fp_per_hour"] = totals["fp"] / (duration / 3600)
        metrics["dice_s_positive_clips"] = sum(dice) / len(dice)
        for key in METRIC_KEYS:
            require(math.isclose(metrics[key], archived[key], abs_tol=1e-12), f"{group}: {key} differs")
        print(
            f"{group:<16} {totals['tp']:>3} {totals['fp']:>3} {totals['fn']:>3}"
            f" {metrics['precision']:>10.1%} {metrics['sensitivity']:>8.1%} {metrics['event_based_f1']:>8.1%}"
            f" {metrics['fp_per_hour']:>10.2f} {metrics['dice_s_positive_clips']:>7.3f}"
        )
    print(f"Verified {len(GROUPS) * len(clips)} case scores.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=ROOT / "vendor/EEGAgentBenchmark")
    parser.add_argument("--evidence", type=Path, default=ROOT / "evidence/five-hour")
    args = parser.parse_args()
    try:
        verify(args.benchmark, args.evidence)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Verification failed: {exc}\n")


if __name__ == "__main__":
    main()
