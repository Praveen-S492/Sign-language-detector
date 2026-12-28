from collections import Counter, deque

import cv2
import joblib
from cvzone.HandTrackingModule import HandDetector

from features import normalize

clf = joblib.load("Model/landmark_model.joblib")
cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)

recent = deque(maxlen=10)   # last 10 confident predictions
THRESHOLD = 0.8

while True:
    ok, img = cap.read()
    if not ok:
        print("Could not read from the camera.")
        break

    hands, img = detector.findHands(img)
    if hands:
        hand = hands[0]
        x, y, w, h = hand["bbox"]
        feats = normalize(hand["lmList"]).reshape(1, -1)
        probs = clf.predict_proba(feats)[0]
        best = probs.argmax()
        if probs[best] >= THRESHOLD:
            recent.append(clf.classes_[best])
        if recent:
            letter = Counter(recent).most_common(1)[0][0]
            cv2.putText(img, letter, (x, max(40, y - 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
    else:
        recent.clear()

    cv2.imshow("Sign language detector", img)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
