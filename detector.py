import cv2
import mediapipe as mp
from config import MIN_DETECTION_CONFIDENCE


class FaceDetector:

    def __init__(self):

        self.mp_face = mp.solutions.face_detection

        self.face_detector = self.mp_face.FaceDetection(
            model_selection=0,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE
        )

    def detect(self, frame):

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        return self.face_detector.process(rgb)

    def draw(self, frame, results):

        if not results.detections:
            return 0

        h, w, _ = frame.shape

        for detection in results.detections:

            bbox = detection.location_data.relative_bounding_box

            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            width = int(bbox.width * w)
            height = int(bbox.height * h)

            cv2.rectangle(
                frame,
                (x, y),
                (x + width, y + height),
                (0, 255, 0),
                2
            )

        return len(results.detections)
    
    def get_faces(self, frame, results):

        faces = []

        if not results.detections:
            return faces

        h, w, _ = frame.shape

        for detection in results.detections:

            bbox = detection.location_data.relative_bounding_box

            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            width = int(bbox.width * w)
            height = int(bbox.height * h)

            x = max(0, x)
            y = max(0, y)

            if x + width > w:
               width = w - x

            if y + height > h:
             height = h - y

            if width > 0 and height > 0:
                faces.append((x, y, width, height))

            return faces