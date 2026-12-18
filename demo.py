"""Live recognition of the WHOLE movement (last 2 seconds).
Usage: python demo.py   (Q to quit)
Needs model.pt from train.py.  For the final pose only use demo_pose.py."""
import argparse
from collections import deque

import cv2
import torch

import common as c
from model import GestureCNN


def run(cap, detector, model, ckpt):
    mean, std = ckpt["mean"], ckpt["std"]
    buffer = deque()                    # (time, features) of the last 2 seconds
    while True:
        frame, feat, now = c.read_frame(cap, detector)
        text = "Show your hand"
        if feat is None:
            buffer.clear()
        else:
            buffer.append((now, feat))
            while now - buffer[0][0] > c.CLIP_SECONDS:
                buffer.popleft()
            text = "Collecting..."
            if len(buffer) >= 10 and now - buffer[0][0] > 0.9 * c.CLIP_SECONDS:
                seq = torch.from_numpy(c.resample(*zip(*buffer)))
                with torch.no_grad():
                    probs = model(((seq - mean) / std).unsqueeze(0)).softmax(1)[0]
                conf, label = probs.max(0)
                text = (f"{c.LABELS[ckpt['classes'][int(label)]]}  {conf.item():.0%}"
                        if conf.item() >= 0.6 else "Not sure")
        c.put_text(frame, text)
        c.put_text(frame, "Whole-movement model", 1, (255, 255, 255))
        cv2.imshow("Demo (whole movement)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    if not c.MODEL_FILE.exists():
        raise SystemExit("model.pt not found. Run train.py first.")
    ckpt = torch.load(c.MODEL_FILE, map_location="cpu", weights_only=True)
    model = GestureCNN(c.N_FEATURES, len(ckpt["classes"]))
    model.load_state_dict(ckpt["state"])
    model.eval()

    detector = c.create_detector()
    cap = c.open_camera(args.camera)
    try:
        run(cap, detector, model, ckpt)
    finally:                        # always free the camera, even after an error
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        detector.close()


if __name__ == "__main__":
    main()
