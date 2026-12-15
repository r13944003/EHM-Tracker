"""Sapiens2 0.4b pose (Goliath-308) through ONNX: numpy/cv2-only crop and
heatmap decode, plus a small onnxruntime wrapper. No torch, no sapiens import,
so EHM-Tracker (Python 3.10) can copy this file as is.

Matches sapiens2 @ imlab-v1 (6a5fa6b):
  crop   = PoseGetBBoxCenterScale(padding=1.25) + PoseTopdownAffine(1024x768, UDP)
           + ImagePreprocessor(bgr_to_rgb, ImageNet mean/std)
  decode = UDPHeatmap(input 768x1024, heatmap 192x256, blur kernel 11).decode
           (argmax + DARK-UDP refinement) mapped back to the frame like
           keypoint2d.py's PoseRunner._decode.
The ONNX graph contains the flip test (input and its mirror, heatmaps averaged
with the Goliath flip indices), so its output is the final heatmap.

    model = Sapiens2PoseONNX("pretrained/sapiens2/sapiens2_0.4b_pose.onnx")
    keypoints, scores = model(frame_bgr, bbox_xyxy)   # [308,2] frame px, [308]
"""
import math

import cv2
import numpy as np

INPUT_W, INPUT_H = 768, 1024          # network input (width, height)
HEATMAP_W, HEATMAP_H = 192, 256
NUM_KEYPOINTS = 308
BBOX_PADDING = 1.25
MEAN_RGB = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD_RGB = np.array([58.395, 57.12, 57.375], dtype=np.float32)
BLUR_KERNEL = 11


def crop_person(frame_bgr, bbox_xyxy):
    """frame_bgr uint8 [H,W,3], bbox x1,y1,x2,y2 -> (input [1,3,1024,768]
    float32 normalized RGB, meta dict for decode_heatmaps)."""
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    center = np.array([x1 + x2, y1 + y2], dtype=np.float32) * 0.5
    scale = np.array([x2 - x1, y2 - y1], dtype=np.float32) * BBOX_PADDING
    aspect = INPUT_W / INPUT_H
    w, h = scale
    scale = np.array([w, w / aspect] if w > h * aspect else [h * aspect, h], dtype=np.float32)

    # get_udp_warp_matrix with rot=0 (float32 like the original)
    warp = np.zeros((2, 3), dtype=np.float32)
    sx = (INPUT_W - 1) / scale[0]
    sy = (INPUT_H - 1) / scale[1]
    warp[0, 0] = sx
    warp[0, 2] = sx * (-0.5 * (center[0] * 2) + 0.5 * scale[0])
    warp[1, 1] = sy
    warp[1, 2] = sy * (-0.5 * (center[1] * 2) + 0.5 * scale[1])
    interp = cv2.INTER_AREA if min(abs(sx), abs(sy)) < 1.0 else cv2.INTER_CUBIC
    crop = cv2.warpAffine(frame_bgr, warp, (INPUT_W, INPUT_H), flags=interp)

    x = (crop[..., ::-1].astype(np.float32) - MEAN_RGB) / STD_RGB
    x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
    return x, dict(center=center, scale=scale)


def _gaussian_blur(heatmaps, kernel=BLUR_KERNEL):
    border = (kernel - 1) // 2
    K, H, W = heatmaps.shape
    for k in range(K):
        origin_max = np.max(heatmaps[k])
        dr = np.zeros((H + 2 * border, W + 2 * border), dtype=np.float32)
        dr[border:-border, border:-border] = heatmaps[k].copy()
        dr = cv2.GaussianBlur(dr, (kernel, kernel), 0)
        heatmaps[k] = dr[border:-border, border:-border].copy()
        heatmaps[k] *= origin_max / np.max(heatmaps[k])
    return heatmaps


def decode_heatmaps(heatmaps, meta):
    """heatmaps [308,256,192] float32 (one person) -> (keypoints [308,2] in
    frame pixels, scores [308]). Same math as UDPHeatmap.decode + PoseRunner."""
    heatmaps = np.ascontiguousarray(heatmaps, dtype=np.float32).copy()
    K, H, W = heatmaps.shape
    flat = heatmaps.reshape(K, -1)
    y, x = np.unravel_index(np.argmax(flat, axis=1), shape=(H, W))
    locs = np.stack((x, y), axis=-1).astype(np.float32)
    scores = np.amax(flat, axis=1)
    locs[scores <= 0.0] = -1

    # refine_keypoints_dark_udp
    hm = _gaussian_blur(heatmaps)
    np.clip(hm, 1e-3, 50.0, hm)
    np.log(hm, hm)
    pad = np.pad(hm, ((0, 0), (1, 1), (1, 1)), mode="edge").flatten()
    index = locs[:, 0] + 1 + (locs[:, 1] + 1) * (W + 2)
    index += (W + 2) * (H + 2) * np.arange(0, K)
    index = index.astype(int).reshape(-1, 1)
    i_ = pad[index]
    ix1, iy1, ix1y1 = pad[index + 1], pad[index + W + 2], pad[index + W + 3]
    ix1_y1_, ix1_, iy1_ = pad[index - W - 3], pad[index - 1], pad[index - 2 - W]
    derivative = np.concatenate([0.5 * (ix1 - ix1_), 0.5 * (iy1 - iy1_)], axis=1).reshape(K, 2, 1)
    dxx = ix1 - 2 * i_ + ix1_
    dyy = iy1 - 2 * i_ + iy1_
    dxy = 0.5 * (ix1y1 - ix1 - iy1 + i_ + i_ - ix1_ - iy1_ + ix1_y1_)
    hessian = np.linalg.inv(np.concatenate([dxx, dxy, dxy, dyy], axis=1).reshape(K, 2, 2) + np.finfo(np.float32).eps * np.eye(2))
    locs = locs - np.einsum("imn,ink->imk", hessian, derivative).squeeze()

    input_size = np.array([INPUT_W, INPUT_H])
    kp = locs / [W - 1, H - 1] * input_size                       # crop px
    kp = kp / input_size * meta["scale"] + meta["center"] - 0.5 * meta["scale"]
    return kp.astype(np.float64), scores.astype(np.float64)


class Sapiens2PoseONNX:
    def __init__(self, onnx_path, device_id=0, providers=None):
        import onnxruntime as ort
        if providers is None:
            providers = [("CUDAExecutionProvider", {"device_id": device_id, "use_tf32": 0}), "CPUExecutionProvider"]
        so = ort.SessionOptions()
        self.session = ort.InferenceSession(onnx_path, so, providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def heatmaps(self, x):
        return self.session.run(None, {self.input_name: x})[0]

    def __call__(self, frame_bgr, bbox_xyxy):
        x, meta = crop_person(frame_bgr, bbox_xyxy)
        return decode_heatmaps(self.heatmaps(x)[0], meta)
