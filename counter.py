# -*- coding: utf-8 -*-
import json
import os
import threading
from datetime import datetime

from concurrent.futures import ThreadPoolExecutor

from ultralytics import YOLO
import cv2
import supervision as sv
from models import db, CountLog
from gender import detect_gender_crop

# ── Per-camera state ──────────────────────────────────────────────────────────
# _cameras[cam_id] = {
#   'running': bool,
#   'frame': bytes | None,
#   'frame_lock': Lock,
#   'stop_event': Event,
#   'thread': Thread | None,
#   'session': {'in': int, 'out': int},
# }
_cameras: dict = {}
_global_lock = threading.Lock()

# Background thread pool for non-blocking gender detection (1 worker on CPU)
_gender_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='gender')

# Semaphore: at most 1 gender task queued at a time.
# Prevents unbounded queue buildup when InsightFace is slower than frame rate.
_gender_sem = threading.Semaphore(1)

# Cache gender per tracker_id so OUT uses the same result as IN.
# Key: tracker_id (int)  Value: 'male' | 'female'
_tid_gender: dict = {}


def _update_gender_bg(log_id: int, crop, tid: int = None) -> None:
    """Detect gender from a pre-extracted crop and update CountLog row.
    Runs in _gender_pool so it never blocks the video thread.
    If tid is provided, caches the result for the OUT crossing."""
    try:
        g = detect_gender_crop(crop)
        if g != 'unknown':
            db.connect(reuse_if_open=True)
            CountLog.update(gender=g).where(CountLog.id == log_id).execute()
            if tid is not None:
                _tid_gender[tid] = g
    except Exception:
        pass
    finally:
        _gender_sem.release()


def _submit_gender(log_id: int, frame, x1, y1, x2, y2, tid: int = None) -> None:
    """Extract crop from frame and schedule async gender detection.
    Skips if a task is already queued (semaphore guards queue depth)."""
    if not _gender_sem.acquire(blocking=False):
        return  # drop — previous task still pending
    fh, fw = frame.shape[:2]
    ix1 = int(max(0, x1)); iy1 = int(max(0, y1))
    ix2 = int(min(fw, x2)); iy2 = int(min(fh, y2))
    if ix2 - ix1 < 32 or iy2 - iy1 < 64:
        _gender_sem.release()
        return
    crop = frame[iy1:iy2, ix1:ix2].copy()
    _gender_pool.submit(_update_gender_bg, log_id, crop, tid)


# ── Periodic gender sampling (Frame Skipping) ─────────────────────────────────
# Instead of detecting gender only at the crossing moment (single frame),
# we sample every GENDER_SAMPLE_EVERY inference frames while the person is
# visible and accumulate votes. Majority wins → more accurate, less CPU per
# inference call, and the result is ready before the crossing event fires.
_tid_gender_votes: dict = {}   # tid_i → {'male': int, 'female': int}


def _update_gender_sample_bg(tid_i: int, crop) -> None:
    """Accumulate a gender vote for tracker_id (background thread)."""
    try:
        g = detect_gender_crop(crop)
        if g == 'unknown':
            return
        votes = _tid_gender_votes.setdefault(tid_i, {'male': 0, 'female': 0})
        votes[g] += 1
        other = 'female' if g == 'male' else 'male'
        if votes['male'] + votes['female'] >= 3 and votes[g] > votes[other]:
            _tid_gender[tid_i] = g
    except Exception:
        pass
    finally:
        _gender_sem.release()


def _submit_gender_sample(tid_i: int, frame, x1, y1, x2, y2) -> None:
    """Extract crop and schedule a periodic gender vote (non-blocking).
    Skips if a task is already queued."""
    if not _gender_sem.acquire(blocking=False):
        return  # drop — previous task still pending
    fh, fw = frame.shape[:2]
    ix1 = int(max(0, x1)); iy1 = int(max(0, y1))
    ix2 = int(min(fw, x2)); iy2 = int(min(fh, y2))
    if ix2 - ix1 < 32 or iy2 - iy1 < 64:
        _gender_sem.release()
        return
    crop = frame[iy1:iy2, ix1:ix2].copy()
    _gender_pool.submit(_update_gender_sample_bg, tid_i, crop)


def _line_path(cam_id: int) -> str:
    return f'line_config_{cam_id}.json'


def _make_state() -> dict:
    return {
        'running': False,
        'frame': None,
        'frame_lock': threading.Lock(),
        'stop_event': threading.Event(),
        'thread': None,
        'session': {'in': 0, 'out': 0},
    }


def _state(cam_id: int) -> dict:
    with _global_lock:
        if cam_id not in _cameras:
            _cameras[cam_id] = _make_state()
        return _cameras[cam_id]


# ── Public API ────────────────────────────────────────────────────────────────

def start_camera(cam_id: int, url, p1: tuple, p2: tuple):
    with _global_lock:
        # Always create a fresh state so old thread's state is completely separate.
        new_st = _make_state()
        _cameras[cam_id] = new_st
    t = threading.Thread(target=_run, args=(cam_id, url, p1, p2), daemon=True)
    t.start()
    new_st['thread'] = t


def stop_camera(cam_id: int):
    with _global_lock:
        st = _cameras.get(cam_id)
    if st:
        st['stop_event'].set()


def restart_camera(cam_id: int, url=None, p1=None, p2=None):
    import time as _time
    # Capture old thread/event before any state change
    with _global_lock:
        st = _cameras.get(cam_id)
        old_stop   = st['stop_event'] if st else None
        old_thread = st['thread']     if st else None

    if old_stop:
        old_stop.set()
    if old_thread and old_thread.is_alive():
        old_thread.join(timeout=6)
        # Give the OS a moment to release the camera device
        _time.sleep(0.5)

    # Reload line from file if not provided
    if p1 is None:
        lp = _line_path(cam_id)
        if os.path.exists(lp):
            with open(lp) as f:
                cfg = json.load(f)
            p1, p2 = tuple(cfg['p1']), tuple(cfg['p2'])
    # Reload URL from DB if not provided
    if url is None:
        from models import Camera
        cam = Camera.get_or_none(Camera.id == cam_id)
        if cam:
            raw = cam.url
            url = int(raw) if str(raw).isdigit() else raw
    if p1 is not None and url is not None:
        start_camera(cam_id, url, p1, p2)


def stop_all():
    for cam_id in list(_cameras):
        stop_camera(cam_id)


def is_running(cam_id: int = None) -> bool:
    if cam_id is not None:
        return _cameras.get(cam_id, {}).get('running', False)
    return any(s.get('running', False) for s in _cameras.values())


def get_frame(cam_id: int = None) -> bytes | None:
    if cam_id is not None:
        st = _cameras.get(cam_id)
        if st:
            with st['frame_lock']:
                return st['frame']
        return None
    # Return first available frame from any running camera
    for st in _cameras.values():
        with st['frame_lock']:
            if st['frame']:
                return st['frame']
    return None


def get_session_count(cam_id: int = None) -> dict:
    if cam_id is not None:
        return dict(_cameras.get(cam_id, {}).get('session', {'in': 0, 'out': 0}))
    total = {'in': 0, 'out': 0}
    for s in _cameras.values():
        total['in']  += s.get('session', {}).get('in', 0)
        total['out'] += s.get('session', {}).get('out', 0)
    return total


# ── Line config helpers ───────────────────────────────────────────────────────

def load_line(cam_id: int, video_path):
    """Load saved line or open GUI picker. Call from main thread on Windows."""
    lp = _line_path(cam_id)
    if os.path.exists(lp):
        with open(lp) as f:
            cfg = json.load(f)
        p1, p2 = tuple(cfg['p1']), tuple(cfg['p2'])
        print(f'[Line cam{cam_id}] Saved: {p1} -> {p2}')
        return p1, p2
    print(f'[Line cam{cam_id}] No config — opening picker...')
    p1, p2 = pick_line(video_path)
    if p1 is not None:
        save_line(cam_id, p1, p2)
    return p1, p2


def save_line(cam_id: int, p1: tuple, p2: tuple):
    with open(_line_path(cam_id), 'w') as f:
        json.dump({'p1': list(p1), 'p2': list(p2)}, f)
    print(f'[Line cam{cam_id}] Saved: {p1} -> {p2}')


def delete_line(cam_id: int):
    lp = _line_path(cam_id)
    if os.path.exists(lp):
        os.remove(lp)


def has_line(cam_id: int) -> bool:
    return os.path.exists(_line_path(cam_id))


def pick_line(video_path):
    """Open CV2 window for user to click 2 points. Main thread only (Windows)."""
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        print('ERROR: cannot open video:', video_path)
        return None, None

    orig_h, orig_w = frame.shape[:2]
    disp_w = 960
    disp_h = int(orig_h * disp_w / orig_w)
    disp_frame = cv2.resize(frame, (disp_w, disp_h))
    display = disp_frame.copy()
    points = []
    win = 'Set Line | Click 2 points | Enter=Confirm  R=Reset  Q=Quit'

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((x, y))
            cv2.circle(display, (x, y), 7, (0, 255, 0), -1)
            cv2.putText(display, f'P{len(points)}', (x+10, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            if len(points) == 2:
                cv2.line(display, points[0], points[1], (0, 255, 0), 2)
                cv2.putText(display, 'Press Enter to confirm', (10, disp_h-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow(win, display)

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    cv2.putText(display, 'Click Point 1', (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    cv2.imshow(win, display)

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key == 13 and len(points) == 2:
            break
        elif key in (ord('r'), ord('R')):
            points.clear()
            display[:] = disp_frame[:]
            cv2.putText(display, 'Click Point 1', (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            cv2.imshow(win, display)
        elif key in (ord('q'), ord('Q'), 27):
            cv2.destroyAllWindows()
            return None, None

    cv2.destroyAllWindows()
    sx, sy = orig_w / disp_w, orig_h / disp_h
    p1 = (int(points[0][0] * sx), int(points[0][1] * sy))
    p2 = (int(points[1][0] * sx), int(points[1][1] * sy))
    return p1, p2


# ── Core counting loop ────────────────────────────────────────────────────────

def _run(cam_id: int, url, p1: tuple, p2: tuple):
    import json as _json
    import torch, time

    # Capture state and stop_event immediately — start_camera may later replace
    # _cameras[cam_id] with a new state dict, but our local references stay valid.
    st   = _state(cam_id)
    stop = st['stop_event']          # captured before any possible replacement

    st['running'] = True
    db.connect(reuse_if_open=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = YOLO('yolov8n.pt')
    model.to(device)

    box_annotator   = sv.BoxAnnotator(thickness=1)
    label_annotator = sv.LabelAnnotator(
        text_scale=0.35,
        text_thickness=1,
        text_padding=3,
        smart_position=True,
    )

    INFER_WIDTH = 320   # 320→YOLO pads to 256×320 (~3× faster than 480×640)
    SKIP_FRAMES = 5    # run detection every 5th frame (CPU: ~6 fps detection)

    # ── Zone-based crossing (replaces single-line side check) ─────────────────
    # The line defines the CENTER of a zone of width 2×ZONE_HALF_W.
    # A crossing is only counted when a person transitions fully from one side
    # of the zone to the other (A→zone→B or B→zone→A).  People standing still
    # near the line stay inside the zone and never complete a transition.
    ZONE_HALF_W        = 40    # px each side of center line (original resolution)
    CROSS_COOLDOWN     = 20.0  # s — same direction repeated within window → skip
    MIN_ANY_GAP        = 2.0   # s — minimum gap between any two crossings (same person)
    GENDER_SAMPLE_EVERY = 2    # inference frames between periodic gender samples

    def _zone_side(px, py):
        """Return zone region: 'A' (OUT side), 'Z' (crossing band), 'B' (IN side)."""
        dx = p2[0]-p1[0]; dy = p2[1]-p1[1]
        length = max(1.0, (dx*dx + dy*dy)**0.5)
        dist = (dx*(py-p1[1]) - dy*(px-p1[0])) / length
        if dist > ZONE_HALF_W:
            return 'B'
        elif dist < -ZONE_HALF_W:
            return 'A'
        return 'Z'

    STREAK_NEEDED        = 3     # consecutive detection frames to confirm a crossing
    _cross_state         = {}   # tid_i → 'A'|'AZ'|'B'|'BZ'
    _crossing_streak     = {}   # tid_i → consecutive frames count on destination side
    _last_cross          = {}   # tid_i → (direction: str, timestamp: float)
    _last_any_cross      = {}   # tid_i → timestamp of last crossing (any direction)
    _active_tids         = set()
    _gender_sample_frame = 0    # counts inference frames for periodic gender sampling
    session_in           = 0
    session_out          = 0

    # Load today's existing DB totals so the OUT ≤ IN guard works across restarts.
    # session_in/out count only this session; base_* anchors to what was already saved.
    from peewee import fn as _fn
    from datetime import date as _date
    _today = _date.today().isoformat()
    _base_row = (CountLog
                 .select(_fn.SUM(CountLog.in_count).alias('ti'),
                         _fn.SUM(CountLog.out_count).alias('to'))
                 .where(_fn.DATE(CountLog.timestamp) == _today,
                        (CountLog.camera_id == cam_id) |
                        (CountLog.camera_id.is_null() & (cam_id == 1)))
                 .tuples().first())
    base_in  = (_base_row[0] or 0) if _base_row else 0
    base_out = (_base_row[1] or 0) if _base_row else 0
    print(f'[Counter cam{cam_id}] Start | line {p1}->{p2} | DB today IN={base_in} OUT={base_out}')
    is_file = isinstance(url, str) and os.path.isfile(url)

    while not stop.is_set():
        cap = cv2.VideoCapture(url)
        if not is_file:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # keep only latest frame, no backlog
        src_fps       = cap.get(cv2.CAP_PROP_FPS) or 25
        frame_delay   = 1.0 / src_fps if is_file else 0.0
        frames_rx     = 0
        frame_idx     = 0
        cached_dets   = None
        cached_labels = []

        while cap.isOpened() and not stop.is_set():
            t0 = time.time()
            ret, frame = cap.read()
            if not ret:
                break
            frames_rx += 1
            frame_idx += 1

            # ── Inference: run only every SKIP_FRAMES frames ──────────────────
            if frame_idx % SKIP_FRAMES == 0:
                try:
                    h, w = frame.shape[:2]
                    infer = cv2.resize(frame, (INFER_WIDTH, int(h * INFER_WIDTH / w)))
                    results = model.track(infer, persist=True, classes=[0], conf=0.20,
                                          device=device, tracker='botsort_custom.yaml',
                                          verbose=False)[0]
                    dets = sv.Detections.from_ultralytics(results)

                    sx = w / INFER_WIDTH
                    sy = h / (h * INFER_WIDTH / w)
                    if len(dets) > 0 and dets.xyxy is not None:
                        dets.xyxy[:, [0, 2]] *= sx
                        dets.xyxy[:, [1, 3]] *= sy

                    if dets.tracker_id is not None:
                        _gender_sample_frame += 1
                        do_sample = (_gender_sample_frame % GENDER_SAMPLE_EVERY == 0)
                        _g_sym = {'male': 'M', 'female': 'F', 'unknown': '?'}
                        cached_labels = [
                            f'ID:{tid} {_g_sym.get(_tid_gender.get(int(tid), "unknown"), "?")}'
                            for tid in dets.tracker_id
                        ]
                        for i, tid in enumerate(dets.tracker_id):
                            x1, y1, x2, y2 = dets.xyxy[i]
                            cx, cy = (x1+x2)/2, y2   # foot position, more accurate for line crossing
                            tid_i  = int(tid)
                            zone   = _zone_side(cx, cy)

                            # Accumulate gender votes while person is visible
                            if do_sample and tid_i not in _tid_gender:
                                _submit_gender_sample(tid_i, frame, x1, y1, x2, y2)

                            # First time we see this track — set baseline side
                            if tid_i not in _cross_state:
                                if zone != 'Z':
                                    _cross_state[tid_i] = zone
                                continue

                            prev = _cross_state[tid_i]

                            # Inside the zone band — update state, reset arrival streak
                            if zone == 'Z':
                                if prev == 'A':
                                    _cross_state[tid_i] = 'AZ'
                                elif prev == 'B':
                                    _cross_state[tid_i] = 'BZ'
                                _crossing_streak.pop(tid_i, None)
                                continue

                            # Arrived on A side
                            if zone == 'A':
                                if prev in ('BZ', 'B'):
                                    # Need STREAK_NEEDED consecutive frames on A before OUT fires
                                    sc = _crossing_streak.get(tid_i, 0) + 1
                                    if sc < STREAK_NEEDED:
                                        _crossing_streak[tid_i] = sc
                                        continue  # keep state, accumulate streak
                                    _crossing_streak.pop(tid_i, None)
                                    # Confirmed B→A: person exited (OUT)
                                    now = time.time()
                                    if now - _last_any_cross.get(tid_i, 0) < MIN_ANY_GAP:
                                        _cross_state[tid_i] = 'A'
                                        continue
                                    last = _last_cross.get(tid_i)
                                    if last and last[0] == 'A' and now - last[1] < CROSS_COOLDOWN:
                                        _cross_state[tid_i] = 'A'
                                        continue
                                    total_in  = base_in  + session_in
                                    total_out = base_out + session_out
                                    if tid_i in _active_tids:
                                        _active_tids.discard(tid_i)
                                    elif total_in - total_out <= 0:
                                        print(f'[Counter cam{cam_id}] OUT skip — IN={total_in} OUT={total_out} tid={tid}')
                                        _cross_state[tid_i] = 'A'
                                        continue
                                    _last_cross[tid_i]     = ('A', now)
                                    _last_any_cross[tid_i] = now
                                    session_out += 1
                                    cached_g = _tid_gender.get(tid_i, 'unknown')
                                    log = CountLog.create(
                                        timestamp=datetime.now(),
                                        in_count=0, out_count=1,
                                        camera_id=cam_id, gender=cached_g)
                                    if cached_g == 'unknown':
                                        _submit_gender(log.id, frame, x1, y1, x2, y2, tid=tid_i)
                                    print(f'[Counter cam{cam_id}] OUT +1 tid={tid} gender={cached_g} store={session_in-session_out}')
                                else:
                                    _crossing_streak.pop(tid_i, None)
                                _cross_state[tid_i] = 'A'

                            # Arrived on B side
                            elif zone == 'B':
                                if prev in ('AZ', 'A'):
                                    # Need STREAK_NEEDED consecutive frames on B before IN fires
                                    sc = _crossing_streak.get(tid_i, 0) + 1
                                    if sc < STREAK_NEEDED:
                                        _crossing_streak[tid_i] = sc
                                        continue  # keep state, accumulate streak
                                    _crossing_streak.pop(tid_i, None)
                                    # Confirmed A→B: person entered (IN)
                                    now = time.time()
                                    if now - _last_any_cross.get(tid_i, 0) < MIN_ANY_GAP:
                                        _cross_state[tid_i] = 'B'
                                        continue
                                    last = _last_cross.get(tid_i)
                                    if last and last[0] == 'B' and now - last[1] < CROSS_COOLDOWN:
                                        _cross_state[tid_i] = 'B'
                                        continue
                                    if tid_i in _active_tids:
                                        print(f'[Counter cam{cam_id}] IN skip — tid={tid} already inside')
                                        _cross_state[tid_i] = 'B'
                                        continue
                                    _active_tids.add(tid_i)
                                    _last_cross[tid_i]     = ('B', now)
                                    _last_any_cross[tid_i] = now
                                    session_in += 1
                                    log = CountLog.create(
                                        timestamp=datetime.now(),
                                        in_count=1, out_count=0,
                                        camera_id=cam_id, gender='unknown')
                                    _submit_gender(log.id, frame, x1, y1, x2, y2, tid=tid_i)
                                    print(f'[Counter cam{cam_id}] IN +1 tid={tid} store={session_in-session_out}')
                                else:
                                    _crossing_streak.pop(tid_i, None)
                                _cross_state[tid_i] = 'B'

                    else:
                        cached_labels = [''] * len(dets)
                    cached_dets = dets
                except Exception as _exc:
                    print(f'[Counter cam{cam_id}] Frame error (skipping): {_exc}')

            # ── Display: every frame, using cached detections ─────────────────
            draw = frame.copy()
            if cached_dets is not None:
                draw = box_annotator.annotate(scene=draw, detections=cached_dets)
                draw = label_annotator.annotate(scene=draw, detections=cached_dets,
                                                labels=cached_labels)

            # Draw line + labels
            h_f, w_f = draw.shape[:2]
            dx, dy = p2[0]-p1[0], p2[1]-p1[1]
            seg = max(1, (dx*dx+dy*dy)**0.5)
            nx, ny = dy/seg, -dx/seg
            # Zone band: two parallel boundary lines flanking the center
            zox, zoy = int(nx*ZONE_HALF_W), int(ny*ZONE_HALF_W)
            cv2.line(draw, (p1[0]+zox, p1[1]+zoy), (p2[0]+zox, p2[1]+zoy),
                     (0, 180, 180), 1, cv2.LINE_AA)
            cv2.line(draw, (p1[0]-zox, p1[1]-zoy), (p2[0]-zox, p2[1]-zoy),
                     (0, 180, 180), 1, cv2.LINE_AA)
            # Center line: black outline then bright cyan
            cv2.line(draw, p1, p2, (0,   0,   0), 3, cv2.LINE_AA)
            cv2.line(draw, p1, p2, (0, 255, 255), 1, cv2.LINE_AA)
            off = min(w_f, h_f)//8
            mx, my = (p1[0]+p2[0])//2, (p1[1]+p2[1])//2
            ix = int(max(5, min(w_f-60, mx+nx*off)))
            iy = int(max(20, min(h_f-5,  my+ny*off)))
            ox = int(max(5, min(w_f-70, mx-nx*off)))
            oy = int(max(20, min(h_f-5,  my-ny*off)))
            # IN / OUT labels with black shadow for readability
            for col, txt, px, py in [
                ((0,220,0),   'IN',  ix, iy),
                ((60,60,255), 'OUT', ox, oy),
            ]:
                cv2.putText(draw, txt, (px+1, py+1),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0,0,0), 3, cv2.LINE_AA)
                cv2.putText(draw, txt, (px, py),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, col,     2, cv2.LINE_AA)
            # Counter overlay (top-left) with shadow
            for col, txt, ty in [
                ((0,220,0),   f'CAM{cam_id} IN:{session_in}', 38),
                ((60,60,255), f'OUT:{session_out}',           78),
            ]:
                cv2.putText(draw, txt, (11, ty+1),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,0), 4, cv2.LINE_AA)
                cv2.putText(draw, txt, (10, ty),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, col,     2, cv2.LINE_AA)

            # Preserve aspect ratio: cap longest side at 960 px
            dh, dw = draw.shape[:2]
            if dw >= dh:
                disp_w, disp_h = 960, max(1, int(dh * 960 / dw))
            else:
                disp_h, disp_w = 960, max(1, int(dw * 960 / dh))
            disp = cv2.resize(draw, (disp_w, disp_h))
            _, jpeg = cv2.imencode('.jpg', disp, [cv2.IMWRITE_JPEG_QUALITY, 88])
            with st['frame_lock']:
                st['frame'] = jpeg.tobytes()
            st['session']['in']  = session_in
            st['session']['out'] = session_out

            # Throttle video file playback to original FPS
            if is_file and frame_delay > 0:
                elapsed = time.time() - t0
                remaining = frame_delay - elapsed
                if remaining > 0:
                    time.sleep(remaining)

            # ── Periodic cleanup of unbounded state dicts ─────────────────────
            # BoT-SORT reuses IDs; old entries accumulate — purge stale ones.
            if frame_idx % 500 == 0:
                _now = time.time()
                _last_cross = {k: v for k, v in _last_cross.items()
                               if _now - v[1] < CROSS_COOLDOWN * 2}
                _last_any_cross = {k: v for k, v in _last_any_cross.items()
                                   if _now - v < CROSS_COOLDOWN * 2}
                if cached_dets is not None and cached_dets.tracker_id is not None:
                    live = {int(t) for t in cached_dets.tracker_id}
                    for k in [k for k in list(_cross_state) if k not in live]:
                        _cross_state.pop(k, None)
                    for k in [k for k in list(_crossing_streak) if k not in live]:
                        _crossing_streak.pop(k, None)
                    for k in [k for k in list(_tid_gender_votes) if k not in live]:
                        _tid_gender_votes.pop(k, None)
                    for k in [k for k in list(_tid_gender) if k not in live and k not in _active_tids]:
                        _tid_gender.pop(k, None)

        cap.release()
        if not stop.is_set():
            if frames_rx == 0:
                print(f'[Counter cam{cam_id}] Stream failed — retrying in 3s...')
                time.sleep(3)
            else:
                print(f'[Counter cam{cam_id}] Stream ended — restarting...')

    st['running'] = False
    print(f'[Counter cam{cam_id}] Stopped')
    if db.is_closed() is False:
        db.close()
