"""Record training clips.  Usage: python collect.py --person p01 --exercise A --reps 8"""
import argparse
import time

import cv2
import numpy as np

import common as c


def record(args, out, detector, cap):
    wanted = [i for i, name in enumerate(c.LABELS)
              if i == 0 or args.exercise in ("all", name[0])]

    for label in wanted:
        name = c.LABELS[label]
        done = len(list(out.glob(f"{label:02d}_*.npy")))
        message = ""
        while done < args.reps:
            # wait for SPACE
            while True:
                frame, _, _ = c.read_frame(cap, detector)
                c.put_text(frame, f"{label}: {name}  ({done}/{args.reps})")
                c.put_text(frame, "Relax, SPACE = record  S = skip  Q = quit", 1)
                c.put_text(frame, message, 2, (0, 0, 255))
                cv2.imshow("Collect", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    return False
                if key in (ord(" "), ord("s")):
                    break
            if key == ord("s"):
                break

            start = time.monotonic()
            while time.monotonic() - start < 1.0:       # get ready
                frame, _, _ = c.read_frame(cap, detector)
                c.put_text(frame, f"Get ready: {name}")
                cv2.imshow("Collect", frame)
                cv2.waitKey(1)

            times, feats, total = [], [], 0
            start = time.monotonic()
            while time.monotonic() - start < c.CLIP_SECONDS:
                frame, feat, now = c.read_frame(cap, detector)
                total += 1
                if feat is not None:
                    times.append(now)
                    feats.append(feat)
                c.put_text(frame, f"DO IT AND HOLD: {name}", color=(0, 0, 255))
                cv2.imshow("Collect", frame)
                cv2.waitKey(1)

            if len(feats) < 10 or len(feats) < 0.6 * total:
                message = "Hand not visible enough. Try again."
                continue
            np.save(out / f"{label:02d}_{time.time_ns()}.npy", c.resample(times, feats))
            done += 1
            message = "Saved."
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", required=True, help="id such as p01")
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--exercise", choices=["A", "B", "C", "all"], default="all")
    args = ap.parse_args()

    out = c.DATA_DIR / args.person
    out.mkdir(parents=True, exist_ok=True)
    detector = c.create_detector()
    cap = c.open_camera(args.camera)
    try:
        finished = record(args, out, detector, cap)
    finally:                        # always free the camera, even after an error
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        detector.close()
    print("Finished recording for" if finished else "Stopped. Saved clips are kept for",
          args.person)


if __name__ == "__main__":
    main()
