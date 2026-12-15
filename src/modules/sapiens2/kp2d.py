"""Sapiens2 (Goliath-308) 2D keypoints written into DWPose's 134-point layout, so the rest of EHM-Tracker
(HaMeR hand crops, the 2D keypoint loss and its weights in ehm_refiner) runs unchanged.

DWPose 134 layout (src/modules/dwpose): 0-17 OpenPose body, 18-23 feet, 24-91 face (68), 92-112 left hand,
113-133 right hand; each hand is wrist, then thumb/index/middle/ring/pinky from the base joint to the tip.
mode 'sapiens2_hands' replaces only the hands, 'sapiens2' also the body and feet. The face points stay DWPose
(the head crop and FLAME fitting are not touched).
"""
import numpy as np

from .gating import apply_anatomical_gating
from .sapiens2_pose_onnx import Sapiens2PoseONNX

# OpenPose body order: nose, neck, r shoulder, r elbow, r wrist, l shoulder, l elbow, l wrist, r hip, r knee,
# r ankle, l hip, l knee, l ankle, r eye, l eye, r ear, l ear  (the neck is then set to the shoulder midpoint)
BODY = [0, 69, 6, 8, 41, 5, 7, 62, 10, 12, 14, 9, 11, 13, 2, 1, 4, 3]
FEET = [15, 16, 17, 18, 19, 20]  # l big toe, l small toe, l heel, r big toe, r small toe, r heel (same order in both)


def _hand(wrist, first):
    """Goliath lists each finger tip -> base ('4', '3', '2', 'third_joint'); DWPose wants base -> tip."""
    idx = [wrist]
    for f in range(5):
        b = first + 4 * f
        idx += [b + 3, b + 2, b + 1, b]
    return idx


LHAND = _hand(62, 42)
RHAND = _hand(41, 21)
VIS_MIN_POINTS, VIS_MIN_SCORE = 10, 0.3  # a hand is visible when >= 10 of its 21 points score >= 0.3 (plan Q5)


def hand_visible(scores_goliath):
    """{'left': bool, 'right': bool} from gated Goliath scores."""
    return {s: bool((scores_goliath[idx] >= VIS_MIN_SCORE).sum() >= VIS_MIN_POINTS) for s, idx in (('left', LHAND), ('right', RHAND))}


def to_dwpose134(dw_kps, dw_scores, g_kps, g_scores, mode):
    """Return copies of DWPose (keypoints [134,2], scores [134]) with the chosen parts taken from Sapiens2."""
    k, s = np.array(dw_kps, dtype=np.float64, copy=True), np.array(dw_scores, dtype=np.float64, copy=True)
    parts = [(92, LHAND), (113, RHAND)]
    if mode == 'sapiens2':
        parts += [(0, BODY), (18, FEET)]
    for start, idx in parts:
        k[start:start + len(idx)] = g_kps[idx]
        s[start:start + len(idx)] = g_scores[idx]
    if mode == 'sapiens2':  # DWPose's neck is the shoulder midpoint, not Goliath's anatomical neck point
        k[1] = (g_kps[5] + g_kps[6]) / 2
        s[1] = min(g_scores[5], g_scores[6])
    return k, s


class Sapiens2Kp2d:
    def __init__(self, onnx_path, device_id=0):
        self.model = Sapiens2PoseONNX(onnx_path, device_id=device_id)

    def __call__(self, img_rgb, bbox_xyxy):
        """Goliath-308 (keypoints [308,2] image px, gated scores [308], raw scores [308])."""
        kps, scores = self.model(np.ascontiguousarray(img_rgb[..., ::-1]), bbox_xyxy)
        return kps, apply_anatomical_gating(kps, scores), scores
