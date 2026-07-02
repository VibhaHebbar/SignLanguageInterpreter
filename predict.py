"""
Standalone real-time sign prediction from webcam.
"""

from __future__ import annotations

import cv2

from config import MODEL_PATH
from services.gesture_recognizer import GestureRecognizer


def main() -> None:
    recognizer = GestureRecognizer(MODEL_PATH)
    if not recognizer.load_model():
        print(f"Model not found at {MODEL_PATH}. Run train_model.py first.")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    print("Press Q to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        result = recognizer.predict_from_frame(frame)

        if result["success"]:
            text = f"{result['label']} ({result['confidence']:.1f}%)"
            color = (0, 255, 0)
        else:
            text = result["error"] or "Waiting..."
            color = (0, 165, 255)

        cv2.putText(frame, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.imshow("Sign Language Prediction", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    recognizer.close()


if __name__ == "__main__":
    main()
