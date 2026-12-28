import numpy as np


def normalize(lm_list, hand_type="Right"):
    """Turn cvzone's 21 landmarks into 42 numbers that ignore
    hand position, hand size, and which hand it is."""
    p = np.array([[pt[0], pt[1]] for pt in lm_list], dtype=float)  # (21, 2)
    p -= p[0]                          # wrist becomes the origin
    scale = np.abs(p).max()
    if scale == 0:
        scale = 1.0
    p /= scale                         # remove hand size / distance to camera
    if hand_type == "Left":
        p[:, 0] *= -1                  # mirror so both hands look alike
    return p.flatten()
