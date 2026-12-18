"""Run this first.  It checks libraries, the hand model and the camera.
Usage: python check_setup.py        (Q closes the camera window)"""
import argparse
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    print("1. Libraries")
    for name in ("cv2", "mediapipe", "numpy", "torch"):
        try:
            mod = __import__(name)
            print(f"   OK   {name} {getattr(mod, '__version__', '')}")
        except Exception as e:
            print(f"   FAIL {name}: {e}\n   -> pip install -r requirements.txt")
            return
    print("   Python", sys.version.split()[0])

    import cv2
    import common as c

    print("2. Hand model")
    c.ensure_model()                    # explains what to do if it fails
    print(f"   OK   {c.HAND_FILE.name} ({c.HAND_FILE.stat().st_size // 1024} KB)")
    detector = c.create_detector()
    print("   OK   detector created")

    print("3. Camera: show your hand for about 8 seconds")
    cap = c.open_camera(args.camera)
    frames = hands = 0
    try:
        end = time.monotonic() + 8
        while time.monotonic() < end:
            frame, feat, _ = c.read_frame(cap, detector)
            frames += 1
            hands += feat is not None
            c.put_text(frame, "Hand found" if feat is not None else "No hand found")
            cv2.imshow("Check", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        detector.close()

    rate = hands / max(frames, 1)
    print(f"   {frames} frames, hand found in {rate:.0%}")
    if rate > 0.7:
        print("ALL GOOD. Next: python collect.py --person p01 --exercise A")
    elif frames:
        print("Camera works, but the hand was often missed: use better light, keep "
              "the whole hand in view and 40-60 cm from the camera.")


if __name__ == "__main__":
    main()
