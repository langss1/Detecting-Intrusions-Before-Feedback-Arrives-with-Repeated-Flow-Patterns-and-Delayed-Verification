"""Reproduce the IDS paper's pre-fit counts and day-weighted comparisons."""

import argparse
import csv
import math
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parent / "output" / "validasi_R7" / "hasil"
# Archive code, calendar date, and evaluation group in chronological order.
DAYS = (
    ("E2", "14 Feb", "A"),
    ("K7", "15 Feb", "B"),
    ("F2", "16 Feb", "A"),
    ("J7", "20 Feb", "B"),
    ("G2", "21 Feb", "A"),
    ("I2", "22 Feb", "A"),
    ("L7", "23 Feb", "B"),
    ("M7", "28 Feb", "B"),
    ("N7", "1 Mar", "B"),
    ("H2", "2 Mar", "A"),
)
GROUPS = {"A": "awal", "B": "tambahan", "A+B": "semua"}
POLICIES = {"R3": "R6", "R5": "R7", "R10": "p10"}


def load_table(name):
    with (ARCHIVE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def select_one(rows, **criteria):
    matches = [r for r in rows if all(r[k] == v for k, v in criteria.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one record for {criteria}, found {len(matches)}")
    return matches[0]


def total(rows, column):
    return sum(int(r[column]) for r in rows)


def check_rate(label, calculated, archived):
    if not math.isclose(calculated, float(archived), rel_tol=0, abs_tol=1e-7):
        raise ValueError(f"{label}: calculated {calculated}, archived {archived}")


def recall(rows):
    return 100 * (1 - total(rows, "fn") / total(rows, "attacks"))


def prefit_counts(families, daily):
    """Include all attacks from families never used in a model update."""
    result = []
    for code, date, group in DAYS:
        rows = [r for r in families if r["data"] == code]
        day = select_one(daily, data=code, rule=POLICIES["R10"])
        attacks = total(rows, "attacks")
        before = attacks - total(rows, "after")
        hits = total(rows, "hitBefore")
        exclusive = total(rows, "exclusiveBefore")
        if not 0 <= exclusive <= hits <= before <= attacks:
            raise ValueError(f"Inconsistent pre-fit counts for {code}")
        if attacks != int(day["attacks"]) or attacks - total(rows, "hitFinal") != int(day["fn"]):
            raise ValueError(f"Family and daily counts disagree for {code}")
        result.append(dict(
            code=code, date=date, group=group, attacks=attacks, before=before,
            pre_hits=hits, only_repeat=exclusive, other_pre_hits=hits - exclusive,
            pre_miss=before - hits,
        ))
    return result


def policy_days(daily, group, policy, omit=None):
    return [
        select_one(daily, data=code, rule=POLICIES[policy])
        for code, _, subset in DAYS
        if (group == "A+B" or subset == group) and code != omit
    ]


def compare_weights(daily, summary):
    """Check archived totals, then weight attacks and days separately."""
    result = []
    for group, key in GROUPS.items():
        for policy, rule in POLICIES.items():
            rows = policy_days(daily, group, policy)
            saved = select_one(summary, data=key, rule=rule)
            for column in ("n", "attacks", "fp", "fn"):
                if total(rows, column) != int(saved[column]):
                    raise ValueError(f"{group} {policy}: inconsistent {column}")
            pooled = recall(rows)
            mean = sum(recall([r]) for r in rows) / len(rows)
            benign = total(rows, "n") - total(rows, "attacks")
            fpr = 100 * total(rows, "fp") / benign
            cost = 1000 * (total(rows, "fp") + 3 * total(rows, "fn")) / total(rows, "n")
            rates = {"recall": pooled, "macro": mean, "fpr": fpr, "cost": cost}
            for field, value in rates.items():
                check_rate(f"{group} {policy} {field}", value, saved[field])
            result.append(dict(
                group=group, rule=policy, pooled=pooled, daily=mean, FPR=saved["fpr"],
                FP=saved["fp"], FN=saved["fn"], cost=saved["cost"],
            ))
    return result


def describe(days, weights, daily, omissions, intervals):
    hits = total(days, "pre_hits")
    unique = total(days, "only_repeat")
    largest = sorted(days, key=lambda r: r["only_repeat"], reverse=True)[:2]
    names = " and ".join(r["date"] for r in largest)
    print(f"Pre-fit hits: {hits:,} of {total(days, 'before'):,} attacks")
    print(f"Repetition-only hits: {unique:,} ({100 * unique / hits:.2f}% of pre-fit hits)")
    print(f"{names}: {100 * total(largest, 'only_repeat') / unique:.2f}% of repetition-only hits")
    print("\nGroup  Policy   Pooled R   Mean daily R      FPR    False alarms")
    for r in weights:
        print(f"{r['group']:<7}{r['rule']:<8}{r['pooled']:7.2f}%{r['daily']:13.2f}%"
              f"{float(r['FPR']):9.3f}%{int(r['FP']):14,}")

    # The archive stores a paired window bootstrap interval for the pooled difference.
    interval = select_one(intervals, group=GROUPS["B"], metric="vsR6")
    low, high = float(interval["low"]), float(interval["high"])
    print(f"\nB, R10 minus R3: archived 95% interval [{low:.2f}, {high:.2f}] pp")
    print("B, omitted date and change in pooled recall (R10 minus R3)")
    for code, date, group in DAYS:
        if group != "B":
            continue
        revised = recall(policy_days(daily, group, "R10", omit=code))
        baseline = recall(policy_days(daily, group, "R3", omit=code))
        gain = revised - baseline
        saved = select_one(omissions, group=GROUPS[group], omitted=code)
        check_rate(f"Omitting {date}", gain, saved["vsR6"])
        print(f"  {date:>6}  {gain:+.2f} pp")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, help="Create a new directory for two CSV summaries"
    )
    args = parser.parse_args()
    daily = load_table("day10.csv")
    days = prefit_counts(load_table("family10.csv"), daily)
    weights = compare_weights(daily, load_table("summary10.csv"))
    describe(days, weights, daily, load_table("loo10.csv"), load_table("ci10.csv"))
    if args.output_dir is not None:
        try:
            args.output_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error("Choose a new output directory. Existing files will be preserved.")
        write_csv(args.output_dir / "ids_prefit.csv", days)
        write_csv(args.output_dir / "ids_weights.csv", weights)


if __name__ == "__main__":
    main()
