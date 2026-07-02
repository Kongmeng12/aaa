# -*- coding: utf-8 -*-
"""
Gender detection — dual-path pipeline:

  PRIMARY   (face visible)  : buffalo_l RetinaFace → face align → genderage.onnx
                               ~14 ms, accurate
  FALLBACK  (back/no face)  : person-attributes-recognition-crossroad-0230 (OpenVINO IR)
                               ~2 ms, full-body, works from any angle

API (unchanged):
  detect_gender_crop(crop)           BGR numpy array → 'male' | 'female' | 'unknown'
  detect_gender(frame, x1,y1,x2,y2) convenience wrapper
"""
import os
import cv2
import numpy as np

_det_app     = None   # InsightFace buffalo_l — face detector
_ga_sess     = None   # genderage.onnx ONNX session
_body_model  = None   # OpenVINO compiled body-attribute model
_load_failed = False

_DET_THRESH = 0.45    # minimum RetinaFace face confidence
_MAX_H      = 192     # cap crop height before face detection

# genderage.onnx outputs raw logits; observed female bias on Asian faces.
# Correct by boosting male logit before comparison.
_MALE_BIAS    = 0.45   # male wins if (male_logit + bias) > female_logit
_FEMALE_CONF  = 0.60   # require this much diff to commit to female; below → unknown

_DIR      = os.path.dirname(os.path.abspath(__file__))
_GA_PATH  = os.path.expanduser('~/.insightface/models/buffalo_l/genderage.onnx')
_ATTR_XML = os.path.join(_DIR, 'person-attributes-recognition-crossroad-0230.xml')


def _load() -> bool:
    global _det_app, _ga_sess, _body_model, _load_failed
    if _det_app is not None:
        return True
    if _load_failed:
        return False
    try:
        import torch
        import onnxruntime as ort
        import openvino as ov
        from insightface.app import FaceAnalysis

        if torch.cuda.is_available():
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            ctx_id    = 0
        else:
            providers = ['CPUExecutionProvider']
            ctx_id    = -1

        # ── Face detector ──────────────────────────────────────────────────────
        _det_app = FaceAnalysis(
            name='buffalo_l',
            providers=providers,
            allowed_modules=['detection'],
        )
        _det_app.prepare(ctx_id=ctx_id, det_size=(160, 160))

        # ── Face gender (genderage.onnx) ───────────────────────────────────────
        if not os.path.exists(_GA_PATH):
            raise FileNotFoundError(f'genderage.onnx not found: {_GA_PATH}')
        _ga_sess = ort.InferenceSession(_GA_PATH, providers=providers)

        # ── Body attribute model (OpenVINO IR, ~2 ms) ─────────────────────────
        if not os.path.exists(_ATTR_XML):
            raise FileNotFoundError(f'Body model not found: {_ATTR_XML}')
        core = ov.Core()
        ov_model = core.read_model(_ATTR_XML)
        _body_model = core.compile_model(ov_model, 'CPU')

        print(f'[Gender] buffalo_l det + genderage.onnx + body-attr model ready '
              f'(male_bias={_MALE_BIAS}).')
        return True
    except Exception as exc:
        print(f'[Gender] Load failed: {exc}')
        _load_failed = True
        return False


def _face_gender(img: np.ndarray, face) -> str:
    """Align detected face to 96×96 and classify via genderage.onnx."""
    from insightface.utils import face_align
    try:
        aligned = face_align.norm_crop(img, landmark=face.kps, image_size=96)
    except Exception:
        x1, y1, x2, y2 = (int(v) for v in face.bbox)
        fh, fw = img.shape[:2]
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(fw, x2); y2 = min(fh, y2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return 'unknown'
        aligned = cv2.resize(img[y1:y2, x1:x2], (96, 96))

    blob = ((aligned.astype(np.float32) / 255.0) - 0.5) / 0.5
    blob = blob.transpose(2, 0, 1)[np.newaxis]               # NCHW
    pred = _ga_sess.run(None, {'data': blob})[0][0]          # (3,) logits
    female_s, male_s = float(pred[0]), float(pred[1])
    age = int(round(pred[2] * 100))
    diff = female_s - male_s
    if diff < _MALE_BIAS:
        result = 'male'
    elif diff > _FEMALE_CONF:
        result = 'female'
    else:
        result = 'unknown'
    print(f'[Gender/face] female={female_s:.3f} male={male_s:.3f} diff={diff:.3f} age={age} -> {result}')
    return result


def _body_gender(crop: np.ndarray) -> str:
    """Classify gender from full-body crop using OpenVINO person-attributes model.
    Input model: [1,3,160,80]  Output[0]: [1,8,1,1]  index-0 = is_male probability."""
    resized = cv2.resize(crop, (80, 160))                # model expects W=80, H=160
    blob    = resized.astype(np.float32).transpose(2, 0, 1)[np.newaxis]
    inp_name = _body_model.input(0).any_name
    attrs    = _body_model({inp_name: blob})[_body_model.output(0)]  # [1,8,1,1]
    is_male  = float(attrs[0, 0, 0, 0])
    if is_male > 0.60:
        result = 'male'
    elif is_male < 0.40:
        result = 'female'
    else:
        result = 'unknown'
    print(f'[Gender/body] is_male={is_male:.3f} -> {result}')
    return result


# ── Public API ─────────────────────────────────────────────────────────────────

def detect_gender_crop(crop: np.ndarray) -> str:
    """
    Classify gender from a pre-extracted person crop (BGR numpy array).

    Uses face detection first; falls back to full-body model if no face found.
    Returns 'male', 'female', or 'unknown'.
    """
    if not _load():
        return 'unknown'
    if crop is None or crop.size == 0:
        return 'unknown'

    ch, cw = crop.shape[:2]
    if cw < 32 or ch < 64:
        return 'unknown'

    # Downscale for face detector speed
    if ch > _MAX_H:
        img = cv2.resize(crop, (int(cw * _MAX_H / ch), _MAX_H))
    else:
        img = crop

    # ── Primary: face-based ───────────────────────────────────────────────────
    try:
        faces = _det_app.get(img)
    except Exception as exc:
        print(f'[Gender] Detection error: {exc}')
        faces = []

    if faces:
        face = max(faces, key=lambda f: f.det_score)
        if face.det_score >= _DET_THRESH:
            return _face_gender(img, face)

    # ── Fallback: body-based (back view / occluded face) ─────────────────────
    return _body_gender(img)


