from blur import FaceBlur
from detector import FaceDetector
from camera import Camera
import cv2

camera = Camera()
detector = FaceDetector()
blur = FaceBlur()

try:

    camera.start()

    while True:

        success, frame = camera.read()

        if not success:
            break


        results = detector.detect(frame)

        faces = detector.get_faces(frame, results)

        face_count = detector.draw(frame, results)

        for x, y, w, h in faces:

         blur.apply(frame, x, y, w, h)

         cv2.rectangle(
             frame,
             (x, y),
             (x + w, y + h),
             (255, 222, 180),
             2
        )


        cv2.putText(
            frame,
            f"Faces : {face_count}",
            (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 200, 150),
            2
)

        cv2.imshow("Face Blur System", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        

finally:

    camera.stop()
    cv2.destroyAllWindows()