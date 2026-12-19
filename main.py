import cv2
import os
import time

from datetime import datetime

from camera import Camera
from detector import FaceDetector
from blur import FaceBlur
from processing import ImageProcessor


WINDOW_NAME = "FaceBlur | Computer Vision"


def draw_overlay(frame, processor, face_count, fps):
    height, width = frame.shape[:2]

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (0, 0),
        (width, 85),
        (20, 20, 20),
        -1
    )

    cv2.addWeighted(
        overlay, 0.65, frame, 0.35, 0, frame
    )

    mode_name = processor.MODES[processor.mode]

    cv2.putText(
        frame,
        f"MODE: {mode_name}",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (80, 220, 255),
        2
    )

    cv2.putText(
        frame,
        f"Faces: {face_count}   FPS: {fps:.1f}",
        (15, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Strength: {processor.strength}",
        (width - 190, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (120, 255, 150),
        2
    )


def save_frame(frame):
    os.makedirs("captures", exist_ok=True)

    filename = datetime.now().strftime(
        "captures/capture_%Y%m%d_%H%M%S.png"
    )

    success = cv2.imwrite(filename, frame)

    if success:
        print(f"[SAVED] {filename}")
    else:
        print("[ERROR] Could not save image.")


def main():
    camera = Camera()
    detector = FaceDetector()
    blur = FaceBlur()
    processor = ImageProcessor()

    previous_time = time.perf_counter()

    try:
        camera.start()

        print("\n" + "=" * 45)
        print("       FACEBLUR | COMPUTER VISION")
        print("=" * 45)

        print("\n[PROCESSING MODES]")
        for key, name in processor.MODES.items():
            print(f"  {key.upper():<5} : {name}")

        print("\n[CONTROLS]")
        print("  + / - : Adjust strength")
        print("  S     : Save processed image")
        print("  Q/ESC : Exit")

        print("\n" + "=" * 45 + "\n")

        while True:
            success, frame = camera.read()

            if not success or frame is None:
                print("[ERROR] Camera frame unavailable.")
                break

            results = detector.detect(frame)
            faces = detector.get_faces(frame, results)

            output = processor.process(frame.copy())

            if processor.mode == "6":
                for x, y, w, h in faces:
                    blur.apply(output, x, y, w, h)

            for x, y, w, h in faces:
                cv2.rectangle(
                    output,
                    (x, y),
                    (x + w, y + h),
                    (80, 220, 120),
                    2
                )

            current_time = time.perf_counter()
            elapsed = current_time - previous_time
            previous_time = current_time

            fps = 1 / elapsed if elapsed > 0 else 0

            draw_overlay(
                output,
                processor,
                len(faces),
                fps
            )

            cv2.imshow(WINDOW_NAME, output)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

            elif key < 128 and chr(key).lower() in processor.MODES:
                processor.set_mode(chr(key).lower())

            elif key in (ord("+"), ord("=")):
                processor.increase_strength()

            elif key in (ord("-"), ord("_")):
                processor.decrease_strength()

            elif key == ord("s"):
                save_frame(output)

    except Exception as error:
        print(f"[ERROR] {error}")

    finally:
        camera.stop()

        if hasattr(detector, "face_detector"):
            detector.face_detector.close()

        cv2.destroyAllWindows()
        print("FaceBlur stopped.")


if __name__ == "__main__":
    main()