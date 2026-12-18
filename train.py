"""Train the classifier.  Usage: python train.py"""
import argparse

import numpy as np
import torch
from torch import nn

import augment
import common as c
from model import GestureCNN


def load_data(exercise="all", people=None):
    """Load clips. exercise: A, B, C or all (Rest is always included).
    people: list of person folders to use, or None for everyone."""
    X, y, who = [], [], []
    for path in sorted(c.DATA_DIR.glob("*/*.npy")):
        label = int(path.name[:2])
        if exercise != "all" and label != 0 and c.LABELS[label][0] != exercise:
            continue
        if people and path.parent.name not in people:
            continue
        X.append(np.load(path))
        y.append(int(path.name[:2]))
        who.append(path.parent.name)
    if not X:
        raise SystemExit("No data found for this choice. Run collect.py first, "
                         "or check --exercise / --people.")
    return np.stack(X), np.array(y), np.array(who)



def split(y, who):
    rng = np.random.default_rng(42)

    train = np.zeros(len(y), dtype=bool)
    test = np.zeros(len(y), dtype=bool)

    for person in np.unique(who):
        person_idx = np.where(who == person)[0]

        for label in np.unique(y[person_idx]):
            idx = person_idx[y[person_idx] == label]
            idx = rng.permutation(idx)

            if len(idx) < 2:
                raise SystemExit(
                    f"Person {person} has less than 2 clips "
                    f"for class {label}."
                )

            n_train = max(1, int(len(idx) * 0.75))
            n_train = min(n_train, len(idx) - 1)

            train[idx[:n_train]] = True
            test[idx[n_train:]] = True

        print(
            f"{person}: "
            f"{train[person_idx].sum()} training clips, "
            f"{test[person_idx].sum()} testing clips"
        )

    return train, test



def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--exercise", choices=["A", "B", "C", "all"], default="all",
                    help="train only on this exercise set (plus Rest)")
    ap.add_argument("--people", default="",
                    help="comma-separated person folders, e.g. p01,p02 (default: all)")
    ap.add_argument("--aug-copies", type=int, default=8,
                    help="random variations (left/right hand, tilt, noise, speed) "
                         "added per training clip; 0 = no augmentation")
    args = ap.parse_args(argv)
    people = [x.strip() for x in args.people.split(",") if x.strip()]

    torch.manual_seed(0)
    X, y, who = load_data(args.exercise, people)
    classes = np.unique(y)                      # only what you recorded
    wanted = [i for i, n in enumerate(c.LABELS)
              if i == 0 or args.exercise in ("all", n[0])]
    missing = [c.LABELS[i] for i in wanted if i not in classes]
    if missing and args.exercise != "all":
        print(f"Not recorded yet, so NOT recognised ({len(missing)}): "
              + "; ".join(missing[:6]) + (" ..." if len(missing) > 6 else ""))
    print("People used:", ", ".join(sorted(set(who))))
    if len(classes) < 2 or 0 not in classes:
        raise SystemExit("Record Rest and at least one movement.")
    print(f"Training on {len(classes)} of {len(c.LABELS)} classes")
    y = np.searchsorted(classes, y)             # ids -> 0..n-1
    train, test = split(y, who)
    if not test.any():
        raise SystemExit("Record at least 2 repetitions of each movement.")
    if len(np.unique(y[train])) < len(classes):
        raise SystemExit("Some movements were recorded only by test people. "
                         "Have everyone record the same movements.")

    Xtr_np, ytr_np = X[train], y[train]
    n_real = len(Xtr_np)
    Xtr_np, ytr_np = augment.augment_clips(Xtr_np, ytr_np, args.aug_copies)
    if args.aug_copies > 0:
        print(f"Augmentation: {n_real} real training clips -> {len(Xtr_np)} "
              f"(test clips stay real)")

    mean = Xtr_np.mean(axis=(0, 1))
    std = Xtr_np.std(axis=(0, 1)) + 1e-6
    Xtr = torch.tensor((Xtr_np - mean) / std, dtype=torch.float32)
    Ytr = torch.tensor(ytr_np, dtype=torch.long)
    Xte = torch.tensor((X[test] - mean) / std, dtype=torch.float32)

    model = GestureCNN(c.N_FEATURES, len(classes))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, 301):
        model.train()
        total = 0.0
        for batch in torch.randperm(len(Xtr)).split(32):
            xb = Xtr[batch] + 0.05 * torch.randn_like(Xtr[batch])   # augmentation
            loss = loss_fn(model(xb), Ytr[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        if epoch % 10 == 0:
            print(f"epoch {epoch}: loss {total / len(Xtr):.3f}")

    model.eval()
    with torch.no_grad():
        pred = model(Xte).argmax(1).numpy()
    truth = y[test]
    print(f"\nTest accuracy: {(pred == truth).mean():.1%}")
    names = [c.LABELS[k] for k in classes]
    for i, name in enumerate(names):
        m = truth == i
        if m.any():
            wrong = pred[m][pred[m] != i]
            note = f"  (often seen as {names[np.bincount(wrong).argmax()]})" if len(wrong) else ""
            print(f"  {name:52s} {(pred[m] == i).mean():.0%}{note}")

    torch.save({"state": model.state_dict(), "classes": classes.tolist(),
                "mean": torch.tensor(mean), "std": torch.tensor(std)}, c.MODEL_FILE)
    print("Saved", c.MODEL_FILE)


if __name__ == "__main__":
    main()
