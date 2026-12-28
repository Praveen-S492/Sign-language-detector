"""Collect landmark samples for one letter.

Usage:  python collect.py A
Keys:   s = save one sample   r = start/stop auto-recording   q = quit
"""
import csv
import os
import sys

import cv2
from cvzone.HandTrackingModule import HandDetector

from features import normalize

if len(sys.argv) != 2:
    sys.exit("Usage: python collect.py <LETTER>   e.g. python collect.py A")

letter = sys.argv[1].upper()
os.makedirs("Data", exist_ok=True)
path = "Data/landmarks.csv"

cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)
count = 0
recording = False

with open(path, "a", newline="") as f:
    writer = csv.writer(f)
    while True:
        ok, img = cap.read()
        if not ok:
            print("Could not read from the camera.")
            break

        hands, img = detector.findHands(img)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("r"):
            recording = not recording
        if key == ord("q"):
            break

        if hands and (key == ord("s") or recording):
            hand = hands[0]
            writer.writerow([letter] + list(normalize(hand["lmList"], hand["type"])))
            f.flush()
            count += 1

        cv2.putText(img, f"{letter}: {count} saved {'(REC)' if recording else ''}",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow("Collect", img)

cap.release()
cv2.destroyAllWindows()
print(f"Saved {count} samples for {letter} to {path}")
