"""Show how many clips are recorded for each movement and person.
Usage: python data_summary.py"""
from collections import Counter

import common as c


def main():
    counts = Counter()
    people = set()
    for path in c.DATA_DIR.glob("*/*.npy"):
        counts[(path.parent.name, int(path.name[:2]))] += 1
        people.add(path.parent.name)
    if not people:
        print("No data yet. Run collect.py first.")
        return
    people = sorted(people)
    print(f"{'Movement':56s}" + "".join(f"{p:>6s}" for p in people))
    for label, name in enumerate(c.LABELS):
        row = [counts[(p, label)] for p in people]
        if any(row):
            print(f"{label:2d} {name[:52]:53s}" + "".join(f"{n:6d}" for n in row))
    total = sum(counts.values())
    recorded = len({lab for (_, lab) in counts})
    print(f"\n{total} clips, {recorded} of {len(c.LABELS)} classes recorded, "
          f"{len(people)} person(s).")
    if len(people) < 2:
        print("Tip: record at least 2 people so train.py can test on someone unseen.")


if __name__ == "__main__":
    main()
