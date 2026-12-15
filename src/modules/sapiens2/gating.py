"""Anatomical gating of Sapiens2 Goliath-308 scores, copied verbatim from
imlab_monocular1/tools/keypoint2d.py (apply_anatomical_gating and helpers).
The method is the one EVA-Tracker's monocular tracking uses."""
import numpy as np

GOLIATH308_RIGHT_HAND = list(range(21, 42))
GOLIATH308_LEFT_HAND = list(range(42, 63))
GOLIATH308_FACE = list(range(70, 308))
GOLIATH308_LEFT_SHOULDER = 5
GOLIATH308_RIGHT_SHOULDER = 6
GOLIATH308_LEFT_HIP = 9
GOLIATH308_RIGHT_HIP = 10
GOLIATH308_RIGHT_WRIST = 41
GOLIATH308_LEFT_WRIST = 62

# finger points only (wrists 41/62 excluded) and the five knuckles (MCP,
# "*_third_joint") of each hand, keypoints308.py order
GOLIATH308_RIGHT_FINGERS = list(range(21, 41))
GOLIATH308_LEFT_FINGERS = list(range(42, 62))
GOLIATH308_RIGHT_MCP = [24, 28, 32, 36, 40]
GOLIATH308_LEFT_MCP = [45, 49, 53, 57, 61]
WRIST_OFFSET_TYPICAL = 0.61


def hand_overlap_ratio(keypoints, scores, valid_threshold=0.1):
    """Median distance between corresponding left/right FINGER points (index
    i vs i+21, same finger joint; wrists excluded), over points valid in both
    hands, divided by the hands' mean pixel extent. ~0.03-0.1 when both
    labels sit on the same physical hand; None if fewer than 5 points are
    valid in both."""
    r, l = np.array(GOLIATH308_RIGHT_FINGERS), np.array(GOLIATH308_LEFT_FINGERS)
    v = (scores[r] > valid_threshold) & (scores[l] > valid_threshold)
    if v.sum() < 5:
        return None
    pr, pl = keypoints[r][v], keypoints[l][v]
    scale = np.mean([np.ptp(pr, axis=0).max(), np.ptp(pl, axis=0).max()])
    return float(np.median(np.linalg.norm(pr - pl, axis=1)) / max(scale, 1e-6))


def wrist_offset(keypoints, wrist, mcp, fingers):
    """Distance from the wrist to its own knuckle centroid over the finger
    cluster's extent. Real hands (both hands visible, all videos): median
    0.61, 5-95% 0.29-0.86; a mislabelled wrist is far outside on either side
    (IMG_0867: 3+ when put at the elbow, 0.05 when collapsed onto the
    knuckles)."""
    return float(np.linalg.norm(keypoints[wrist] - keypoints[mcp].mean(axis=0)) / max(np.ptp(keypoints[fingers], axis=0).max(), 1e-6))


def apply_anatomical_gating(keypoints, scores, hand_overlap_max=0.3, face_outlier_ratio=5.0, face_outlier_torso=0.4, valid_threshold=0.1):
    """Adapted from imlab_dome1's keypoint3d.py (see its docstring for the
    evidence): Sapiens2's confidence doesn't drop for two failure modes, so
    they are caught by position instead.

    1. Hand collapse: with one hand invisible, Sapiens2 labels the visible
       hand as both hands. dome1 zeroes the lower-scoring hand whenever the
       wrists are close (< 0.2 torso lengths). Monocular needs a different
       test: (a) two real hands legitimately overlap in 2D in side views
       (arms stretched forward, hands clasped) and no other camera can
       recover a wrongly deleted one; (b) the duplicate's wrist is not
       always next to the visible one -- IMG_0867's deep squat put it at the
       elbow while all 20 finger points sat on the other hand. So the test is
       the finger clusters alone: hand_overlap_ratio() < hand_overlap_max
       means one hand labelled twice (by eye on this dataset: < ~0.3 is
       always a duplicate, >= ~0.4 two real hands, clasped ones included).
       The hand whose wrist is clearly more off its own knuckles than the
       other's (wrist_offset() vs the typical 0.61, either direction) is
       zeroed (whole 21-point cluster); otherwise the lower-scoring hand.
    2. Face outliers: zero face points far from the face cluster's median
       center -- mostly pupil-border points that land hundreds of px away
       with scores up to ~0.96. dome1 uses only "> face_outlier_ratio * the
       median point distance", but face landmarks are dense around the eyes,
       so in profile that median is tiny and the visible ear, lips and chin
       (8-15x) got zeroed on almost every side-view frame. A point now also
       has to be farther than face_outlier_torso * torso length: no real
       face point is more than ~0.3 torso lengths from the face center
       (head height is ~0.45 torso), while keeping the relative test guards
       against foreshortened torsos when bending over.

    Returns a corrected copy of `scores`; positions are never modified."""
    scores = scores.copy()

    torso_lengths = [
        np.linalg.norm(keypoints[a] - keypoints[b])
        for a, b in [(GOLIATH308_LEFT_SHOULDER, GOLIATH308_LEFT_HIP), (GOLIATH308_RIGHT_SHOULDER, GOLIATH308_RIGHT_HIP)]
        if scores[a] > valid_threshold and scores[b] > valid_threshold
    ]
    torso_scale = float(np.mean(torso_lengths)) if torso_lengths else None

    overlap = hand_overlap_ratio(keypoints, scores, valid_threshold)
    if overlap is not None and overlap < hand_overlap_max:
        off_l = wrist_offset(keypoints, GOLIATH308_LEFT_WRIST, GOLIATH308_LEFT_MCP, GOLIATH308_LEFT_FINGERS)
        off_r = wrist_offset(keypoints, GOLIATH308_RIGHT_WRIST, GOLIATH308_RIGHT_MCP, GOLIATH308_RIGHT_FINGERS)
        bad_l, bad_r = abs(np.log(max(off_l, 1e-3) / WRIST_OFFSET_TYPICAL)), abs(np.log(max(off_r, 1e-3) / WRIST_OFFSET_TYPICAL))
        if abs(bad_l - bad_r) > np.log(2.0):  # one wrist is >2x more off than the other
            left_bad = bad_l > bad_r
        else:
            left_bad = scores[GOLIATH308_LEFT_HAND].mean() < scores[GOLIATH308_RIGHT_HAND].mean()
        scores[GOLIATH308_LEFT_HAND if left_bad else GOLIATH308_RIGHT_HAND] = 0.0

    face_idx = np.array(GOLIATH308_FACE)
    face_valid = face_idx[scores[face_idx] > valid_threshold]
    if len(face_valid) >= 10:
        pts = keypoints[face_valid]
        dists = np.linalg.norm(pts - np.median(pts, axis=0), axis=1)
        typical = float(np.median(dists))
        if typical > 1e-6:
            outlier = dists > face_outlier_ratio * typical
            if torso_scale is not None:
                outlier &= dists > face_outlier_torso * torso_scale
            scores[face_valid[outlier]] = 0.0

    return scores
