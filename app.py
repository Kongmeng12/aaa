import os
from flask import (Flask, render_template, redirect, url_for,
                   request, flash, Response, jsonify)
from dotenv import load_dotenv
load_dotenv(override=True)
from flask_login import LoginManager, login_required, current_user
from werkzeug.security import generate_password_hash
from models import User, Camera, CountLog, init_db
from counter import (load_line, start_camera, stop_camera, stop_all,
                     restart_camera, save_line, delete_line,
                     has_line, is_running, get_frame)
from auth import auth as auth_blueprint

DEBUG = os.environ.get('FLASK_DEBUG', 'false').lower() in ('true', '1', 'yes')

app = Flask(__name__)
app.secret_key = os.environ['SECRET_KEY']

login_manager = LoginManager(app)
login_manager.login_view = 'auth.login'
app.register_blueprint(auth_blueprint)


@login_manager.user_loader
def load_user(user_id):
    return User.get_or_none(User.id == int(user_id))


# ── Helpers ───────────────────────────────────────────────────────────────────

def _url(raw):
    return int(raw) if str(raw).isdigit() else raw


def _active_cameras():
    return list(Camera.select().where(Camera.active == True).order_by(Camera.id))


# ── Live view (index) ─────────────────────────────────────────────────────────

@app.route('/')
@login_required
def index():
    from peewee import fn
    from datetime import date
    cameras = _active_cameras()
    cam_id  = int(request.args.get('cam', cameras[0].id if cameras else 1))
    today   = date.today().isoformat()

    def _cam_filter(q):
        return q.where(
            (CountLog.camera_id == cam_id) |
            (CountLog.camera_id.is_null() & (cam_id == 1))
        )

    row = _cam_filter(
        CountLog.select(fn.SUM(CountLog.in_count).alias('ti'),
                        fn.SUM(CountLog.out_count).alias('to'))
                .where(fn.DATE(CountLog.timestamp) == today)
    ).tuples().first()
    in_val  = (row[0] or 0) if row else 0
    out_val = (row[1] or 0) if row else 0

    gq = _cam_filter(
        CountLog.select(CountLog.gender,
                        fn.SUM(CountLog.in_count).alias('g_in'))
                .where(fn.DATE(CountLog.timestamp) == today)
                .group_by(CountLog.gender)
    ).namedtuples()
    gender_c = {r.gender: (r.g_in or 0) for r in gq}

    return render_template('index.html',
                           in_c=in_val, out_c=out_val, today=today,
                           male_c=gender_c.get('male', 0),
                           female_c=gender_c.get('female', 0),
                           unknown_c=gender_c.get('unknown', 0),
                           cameras=cameras, cam_id=cam_id)


# ── Video feed ────────────────────────────────────────────────────────────────

@app.route('/video_feed')
@app.route('/video_feed/<int:cam_id>')
@login_required
def video_feed(cam_id=None):
    import time
    if cam_id is None:
        cams = _active_cameras()
        cam_id = cams[0].id if cams else 1

    def generate():
        while True:
            frame = get_frame(cam_id)
            if frame:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(0.04)

    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


# ── SSE stream ────────────────────────────────────────────────────────────────

@app.route('/stream')
@login_required
def stream():
    import time, json as _json
    from peewee import fn
    from datetime import date
    from models import db as _db

    cam_id = request.args.get('cam', None)
    cam_id = int(cam_id) if cam_id else None

    def generate():
        _db.connect(reuse_if_open=True)
        try:
            while True:
                today = date.today().isoformat()

                def _cf(q):
                    if cam_id is not None:
                        return q.where(
                            (CountLog.camera_id == cam_id) |
                            (CountLog.camera_id.is_null() & (cam_id == 1))
                        )
                    return q

                row = _cf(
                    CountLog.select(fn.SUM(CountLog.in_count).alias('ti'),
                                    fn.SUM(CountLog.out_count).alias('to'))
                            .where(fn.DATE(CountLog.timestamp) == today)
                ).tuples().first()
                in_val   = (row[0] or 0) if row else 0
                out_val  = (row[1] or 0) if row else 0
                in_store = max(0, in_val - out_val)

                gq = _cf(
                    CountLog.select(CountLog.gender,
                                    fn.SUM(CountLog.in_count).alias('g_in'))
                            .where(fn.DATE(CountLog.timestamp) == today)
                            .group_by(CountLog.gender)
                ).namedtuples()
                gd = {r.gender: (r.g_in or 0) for r in gq}

                yield f"data: {_json.dumps({'in': in_val, 'out': out_val, 'in_store': in_store, 'male': gd.get('male', 0), 'female': gd.get('female', 0), 'unknown': gd.get('unknown', 0)})}\n\n"
                time.sleep(2)
        finally:
            if not _db.is_closed():
                _db.close()

    return Response(generate(), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


# ── Status API ────────────────────────────────────────────────────────────────

@app.route('/api/status')
@login_required
def api_status():
    cams = _active_cameras()
    per_cam = {cam.id: {'name': cam.name, 'running': is_running(cam.id)} for cam in cams}
    return jsonify({
        'running': is_running(),
        'cameras': per_cam,
    })


# ── Live reload ───────────────────────────────────────────────────────────────

@app.route('/api/livereload')
@login_required
def livereload():
    import glob, hashlib, time

    def file_hash():
        h = hashlib.md5()
        for pattern in ('templates/*.html', '*.py'):
            for f in sorted(glob.glob(pattern)):
                try:
                    h.update(f.encode())
                    h.update(str(os.path.getmtime(f)).encode())
                except OSError:
                    pass
        return h.hexdigest()

    def generate():
        last = file_hash()
        yield "data: ok\n\n"
        while True:
            time.sleep(1)
            cur = file_hash()
            if cur != last:
                last = cur
                yield "data: reload\n\n"
            else:
                yield "data: ping\n\n"

    return Response(generate(), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


# ── Dashboard ─────────────────────────────────────────────────────────────────

@app.route('/dashboard')
@login_required
def dashboard():
    from peewee import fn, SQL
    from datetime import date, timedelta

    cameras = _active_cameras()
    cam_id  = request.args.get('cam', None)
    cam_id  = int(cam_id) if cam_id else None  # None = all cameras

    default_from = (date.today() - timedelta(days=29)).isoformat()
    default_to   = date.today().isoformat()
    from_date = request.args.get('from', default_from)
    to_date   = request.args.get('to',   default_to)

    def cam_filter(q):
        if cam_id is not None:
            return q.where(
                (CountLog.camera_id == cam_id) |
                (CountLog.camera_id.is_null() & (cam_id == 1))
            )
        return q

    daily_q = cam_filter(
        CountLog.select(
            fn.DATE(CountLog.timestamp).alias('date'),
            fn.SUM(CountLog.in_count).alias('ti'),
            fn.SUM(CountLog.out_count).alias('to')
        ).where(fn.DATE(CountLog.timestamp).between(from_date, to_date))
         .group_by(fn.DATE(CountLog.timestamp))
         .order_by(SQL('date'))
    ).tuples()

    daily_rows  = list(daily_q)
    chart_dates = [str(r[0]) for r in daily_rows]
    chart_in    = [r[1] for r in daily_rows]
    chart_out   = [r[2] for r in daily_rows]

    # Gender breakdown per day
    gender_daily_q = cam_filter(
        CountLog.select(
            fn.DATE(CountLog.timestamp).alias('date'),
            CountLog.gender,
            fn.SUM(CountLog.in_count).alias('g_in')
        ).where(fn.DATE(CountLog.timestamp).between(from_date, to_date))
         .group_by(fn.DATE(CountLog.timestamp), CountLog.gender)
         .order_by(SQL('date'))
    ).tuples()
    _gbd = {}
    for _d, _g, _gi in gender_daily_q:
        _gbd.setdefault(str(_d), {'male': 0, 'female': 0, 'unknown': 0})
        if _g in ('male', 'female', 'unknown'):
            _gbd[str(_d)][_g] = _gi or 0
    chart_male    = [_gbd.get(d, {}).get('male',    0) for d in chart_dates]
    chart_female  = [_gbd.get(d, {}).get('female',  0) for d in chart_dates]
    chart_unknown = [_gbd.get(d, {}).get('unknown', 0) for d in chart_dates]

    hourly_q = cam_filter(
        CountLog.select(
            fn.STRFTIME('%H', CountLog.timestamp).alias('hr'),
            fn.SUM(CountLog.in_count).alias('ti'),
            fn.SUM(CountLog.out_count).alias('to')
        ).where(fn.DATE(CountLog.timestamp).between(from_date, to_date))
         .group_by(fn.STRFTIME('%H', CountLog.timestamp))
         .order_by(SQL('hr'))
    ).tuples()

    hourly_data    = {r[0]: (r[1] or 0, r[2] or 0) for r in hourly_q}
    chart_hours    = [f'{h:02d}:00' for h in range(24)]
    chart_hour_in  = [hourly_data.get(f'{h:02d}', (0, 0))[0] for h in range(24)]
    chart_hour_out = [hourly_data.get(f'{h:02d}', (0, 0))[1] for h in range(24)]

    return render_template('dashboard.html',
                           cameras=cameras, cam_id=cam_id,
                           daily_rows=list(reversed(daily_rows)),
                           chart_dates=chart_dates,
                           chart_in=chart_in, chart_out=chart_out,
                           chart_male=chart_male, chart_female=chart_female,
                           chart_unknown=chart_unknown,
                           chart_hours=chart_hours,
                           chart_hour_in=chart_hour_in,
                           chart_hour_out=chart_hour_out,
                           from_date=from_date, to_date=to_date)


# ── Admin: users ──────────────────────────────────────────────────────────────

@app.route('/admin')
@login_required
def admin():
    if current_user.role != 'admin':
        flash('Access denied')
        return redirect(url_for('index'))
    users     = list(User.select())
    cameras   = list(Camera.select().order_by(Camera.id))
    cam_lines = {cam.id: has_line(cam.id) for cam in cameras}
    return render_template('admin.html', users=users, cameras=cameras, cam_lines=cam_lines)


@app.route('/admin/add_user', methods=['POST'])
@login_required
def add_user():
    if current_user.role != 'admin':
        return redirect(url_for('index'))
    username = request.form['username'].strip()
    password = request.form['password']
    role     = request.form.get('role', 'viewer')
    if not username or not password:
        flash('ກະລຸນາໃສ່ຊື່ຜູ້ໃຊ້ ແລະ ລະຫັດຜ່ານ')
    elif User.get_or_none(User.username == username):
        flash('ຊື່ຜູ້ໃຊ້ນີ້ມີຢູ່ແລ້ວ')
    else:
        User.create(username=username,
                    password_hash=generate_password_hash(password),
                    role=role)
        flash(f'ສ້າງຜູ້ໃຊ້ "{username}" ສຳເລັດ')
    return redirect(url_for('admin') + '#users')


@app.route('/admin/delete_user/<int:user_id>', methods=['POST'])
@login_required
def delete_user(user_id):
    if current_user.role != 'admin':
        return redirect(url_for('index'))
    if user_id == current_user.id:
        flash('ບໍ່ສາມາດລຶບຕົວເອງໄດ້')
    else:
        user = User.get_or_none(User.id == user_id)
        if user:
            User.delete_by_id(user_id)
            flash(f'ລຶບຜູ້ໃຊ້ "{user.username}" ສຳເລັດ')
    return redirect(url_for('admin') + '#users')


@app.route('/admin/change_password/<int:user_id>', methods=['POST'])
@login_required
def admin_change_password(user_id):
    if current_user.role != 'admin':
        return redirect(url_for('index'))
    new_pw  = request.form.get('new_password', '')
    confirm = request.form.get('confirm_password', '')
    if len(new_pw) < 4:
        flash('ລະຫັດຜ່ານໃໝ່ສັ້ນເກີນໄປ (ຢ່າງໜ້ອຍ 4 ຕົວ)')
    elif new_pw != confirm:
        flash('ລະຫັດຜ່ານໃໝ່ບໍ່ຕົງກັນ')
    else:
        user = User.get_or_none(User.id == user_id)
        if user:
            User.update(password_hash=generate_password_hash(new_pw)) \
                .where(User.id == user_id).execute()
            flash(f'ປ່ຽນລະຫັດຜ່ານຂອງ "{user.username}" ສຳເລັດ')
    return redirect(url_for('admin') + '#users')


# ── Admin: cameras ────────────────────────────────────────────────────────────

@app.route('/admin/camera/add', methods=['POST'])
@login_required
def add_camera():
    if current_user.role != 'admin':
        return redirect(url_for('index'))
    name = request.form.get('name', '').strip()
    url  = request.form.get('camera_url', '0').strip()
    if not name:
        flash('ກະລຸນາໃສ່ຊື່ກ້ອງ')
    else:
        cam = Camera.create(name=name, url=url, active=True)
        flash(f'ເພີ່ມກ້ອງ "{name}" ສຳເລັດ (ID: {cam.id})')
    return redirect(url_for('admin') + '#camera')


@app.route('/admin/camera/<int:cam_id>/edit', methods=['POST'])
@login_required
def edit_camera(cam_id):
    if current_user.role != 'admin':
        return redirect(url_for('index'))
    cam = Camera.get_or_none(Camera.id == cam_id)
    if not cam:
        flash('ບໍ່ພົບກ້ອງ')
        return redirect(url_for('admin') + '#camera')
    name = request.form.get('name', cam.name).strip()
    url  = request.form.get('camera_url', cam.url).strip()
    Camera.update(name=name, url=url).where(Camera.id == cam_id).execute()
    # Restart if running with new URL
    if is_running(cam_id) and url != cam.url:
        restart_camera(cam_id, url=_url(url))
    flash(f'ອັບເດດກ້ອງ "{name}" ສຳເລັດ')
    return redirect(url_for('admin') + '#camera')


@app.route('/admin/camera/<int:cam_id>/delete', methods=['POST'])
@login_required
def delete_camera(cam_id):
    if current_user.role != 'admin':
        return redirect(url_for('index'))
    cam = Camera.get_or_none(Camera.id == cam_id)
    if cam:
        stop_camera(cam_id)
        delete_line(cam_id)
        Camera.delete_by_id(cam_id)
        flash(f'ລຶບກ້ອງ "{cam.name}" ສຳເລັດ')
    return redirect(url_for('admin') + '#camera')


@app.route('/admin/camera/<int:cam_id>/toggle', methods=['POST'])
@login_required
def toggle_camera(cam_id):
    if current_user.role != 'admin':
        return redirect(url_for('index'))
    cam = Camera.get_or_none(Camera.id == cam_id)
    if cam:
        new_active = not cam.active
        Camera.update(active=new_active).where(Camera.id == cam_id).execute()
        if not new_active:
            stop_camera(cam_id)
            flash(f'ປິດກ້ອງ "{cam.name}"')
        else:
            if has_line(cam_id):
                restart_camera(cam_id)
            flash(f'ເປີດກ້ອງ "{cam.name}"')
    return redirect(url_for('admin') + '#camera')


@app.route('/admin/camera/<int:cam_id>/restart', methods=['POST'])
@login_required
def restart_cam_route(cam_id):
    if current_user.role != 'admin':
        return redirect(url_for('index'))
    cam = Camera.get_or_none(Camera.id == cam_id)
    if cam and has_line(cam_id):
        restart_camera(cam_id)
        flash(f'Restart กล้อง "{cam.name}" ສຳເລັດ')
    else:
        flash('ກ້ອງຍັງບໍ່ໄດ້ set line — ກະລຸນາ set line ກ່ອນ')
    return redirect(url_for('admin') + '#camera')


@app.route('/admin/camera/<int:cam_id>/reset_line', methods=['POST'])
@login_required
def reset_cam_line(cam_id):
    if current_user.role != 'admin':
        return redirect(url_for('index'))
    cam = Camera.get_or_none(Camera.id == cam_id)
    if cam:
        stop_camera(cam_id)
        delete_line(cam_id)
        flash(f'ລຶບ line ຂອງ "{cam.name}" ແລ້ວ — ກາລຸນາ set line ໃໝ່')
    return redirect(url_for('admin') + '#camera')


@app.route('/admin/camera/<int:cam_id>/frame')
@login_required
def cam_frame(cam_id):
    """Return a JPEG frame from the camera for the web line-picker.

    IMPORTANT: always captures a fresh frame at the camera's ORIGINAL resolution.
    Do NOT use get_frame() here — that returns a pre-downsampled 640×360 display
    frame, causing line coordinates to be saved at the wrong scale.
    _run() draws the line on the original-resolution frame, so the picker must
    expose the same pixel dimensions so set_cam_line() scales correctly.
    """
    if current_user.role != 'admin':
        return '', 403
    cam = Camera.get_or_none(Camera.id == cam_id)
    if not cam:
        return Response('Camera not found', status=404)

    import threading, cv2 as _cv
    result = [None]

    def grab():
        url = int(cam.url) if str(cam.url).isdigit() else cam.url
        cap = _cv.VideoCapture(url)
        if not cap.isOpened():
            return
        cap.set(_cv.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(10):
            ret, f = cap.read()
            if ret and f is not None:
                result[0] = f          # keep original resolution — do NOT resize
                break
        cap.release()

    t = threading.Thread(target=grab, daemon=True)
    t.start()
    t.join(timeout=15)

    if result[0] is None:
        return Response('No frame available', status=503)

    _, jpeg = _cv.imencode('.jpg', result[0], [_cv.IMWRITE_JPEG_QUALITY, 85])
    return Response(jpeg.tobytes(), mimetype='image/jpeg')


@app.route('/admin/camera/<int:cam_id>/set_line', methods=['POST'])
@login_required
def set_cam_line(cam_id):
    """Save line from web picker and (re)start camera."""
    if current_user.role != 'admin':
        return jsonify({'ok': False, 'error': 'forbidden'}), 403
    try:
        data = request.get_json(force=True, silent=True)
        cam  = Camera.get_or_none(Camera.id == cam_id)
        if not cam:
            return jsonify({'ok': False, 'error': f'camera {cam_id} not found'}), 400
        if not data:
            return jsonify({'ok': False, 'error': 'no JSON body received'}), 400
        # Validate required keys
        for k in ('p1', 'p2', 'orig_w', 'orig_h', 'disp_w', 'disp_h'):
            if k not in data:
                return jsonify({'ok': False, 'error': f'missing key: {k}'}), 400
        disp_w, disp_h = float(data['disp_w']), float(data['disp_h'])
        if disp_w <= 0 or disp_h <= 0:
            return jsonify({'ok': False, 'error': f'invalid disp size: {disp_w}x{disp_h}'}), 400
        sx = float(data['orig_w']) / disp_w
        sy = float(data['orig_h']) / disp_h
        p1 = (int(data['p1'][0] * sx), int(data['p1'][1] * sy))
        p2 = (int(data['p2'][0] * sx), int(data['p2'][1] * sy))
        print(f'[SetLine cam{cam_id}] p1={p1} p2={p2}  '
              f'orig={data["orig_w"]}x{data["orig_h"]} '
              f'disp={disp_w:.0f}x{disp_h:.0f}')
        save_line(cam_id, p1, p2)
        restart_camera(cam_id, url=_url(cam.url), p1=p1, p2=p2)
        return jsonify({'ok': True})
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return jsonify({'ok': False, 'error': str(exc)}), 500


# ── Admin: system ─────────────────────────────────────────────────────────────


@app.route('/admin/adjust_count', methods=['POST'])
@login_required
def adjust_count():
    if current_user.role != 'admin':
        return redirect(url_for('index'))
    from datetime import datetime as dt
    date_str = request.form['adj_date']
    in_adj   = int(request.form.get('in_adj',  0) or 0)
    out_adj  = int(request.form.get('out_adj', 0) or 0)
    cam_id   = int(request.form.get('cam_id', 1) or 1)
    if in_adj != 0 or out_adj != 0:
        CountLog.create(
            timestamp=dt.strptime(date_str + ' 00:00:00', '%Y-%m-%d %H:%M:%S'),
            in_count=in_adj, out_count=out_adj,
            camera_id=cam_id
        )
        flash(f'ປັບ {date_str} cam{cam_id}: IN {in_adj:+d}, OUT {out_adj:+d}')
    return redirect(url_for('admin') + '#data')


@app.route('/admin/add_user_redirect', methods=['POST'])
@login_required
def add_user_redirect():
    return redirect(url_for('add_user'), code=307)


@app.route('/admin/reset_today', methods=['POST'])
@login_required
def reset_today():
    if current_user.role != 'admin':
        return redirect(url_for('index'))
    from peewee import fn
    from datetime import date
    today  = date.today().isoformat()
    cam_id = request.form.get('cam_id', None)
    cam_id = int(cam_id) if cam_id else None
    q = CountLog.delete().where(fn.DATE(CountLog.timestamp) == today)
    if cam_id is not None:
        q = q.where(
            (CountLog.camera_id == cam_id) |
            (CountLog.camera_id.is_null() & (cam_id == 1))
        )
    n = q.execute()
    cam_label = f'cam{cam_id}' if cam_id else 'ທຸກກ້ອງ'
    flash(f'ລຶບຂໍ້ມູນວັນນີ້ ({cam_label}) — {n} records')
    return redirect(url_for('admin') + '#system')


# ── Events (log with gender) ──────────────────────────────────────────────────

@app.route('/events')
@login_required
def events():
    from peewee import fn
    cameras = _active_cameras()
    cam_id  = request.args.get('cam', None)
    gender_filter = request.args.get('gender', None)
    cam_id  = int(cam_id) if cam_id else None
    page    = max(1, int(request.args.get('page', 1)))
    per     = 40

    q = CountLog.select().order_by(CountLog.timestamp.desc())
    if cam_id is not None:
        q = q.where(
            (CountLog.camera_id == cam_id) |
            (CountLog.camera_id.is_null() & (cam_id == 1))
        )
    if gender_filter in ('male', 'female'):
        q = q.where(CountLog.gender == gender_filter)

    total = q.count()
    logs  = list(q.offset((page - 1) * per).limit(per))

    # Gender summary counts for the current filter
    gq = (CountLog.select(
        CountLog.gender,
        fn.SUM(CountLog.in_count).alias('g_in'),
        fn.SUM(CountLog.out_count).alias('g_out'),
    ).group_by(CountLog.gender))
    if cam_id is not None:
        gq = gq.where(
            (CountLog.camera_id == cam_id) |
            (CountLog.camera_id.is_null() & (cam_id == 1))
        )
    gender_stats = {r.gender: {'in': r.g_in or 0, 'out': r.g_out or 0}
                    for r in gq.namedtuples()}

    return render_template('events.html',
                           logs=logs, cameras=cameras, cam_id=cam_id,
                           page=page, per=per, total=total,
                           gender_filter=gender_filter,
                           gender_stats=gender_stats)


# ── Dashboard export / print ──────────────────────────────────────────────────

@app.route('/dashboard/export')
@login_required
def export_csv():
    import csv, io
    from peewee import fn, SQL
    from datetime import date, timedelta
    from_date = request.args.get('from', (date.today()-timedelta(days=29)).isoformat())
    to_date   = request.args.get('to',   date.today().isoformat())
    cam_id    = request.args.get('cam',  None)
    cam_id    = int(cam_id) if cam_id else None

    q = (CountLog
         .select(fn.DATE(CountLog.timestamp).alias('date'),
                 fn.SUM(CountLog.in_count).alias('ti'),
                 fn.SUM(CountLog.out_count).alias('to'))
         .where(fn.DATE(CountLog.timestamp).between(from_date, to_date))
         .group_by(fn.DATE(CountLog.timestamp))
         .order_by(SQL('date')))
    if cam_id is not None:
        q = q.where(
            (CountLog.camera_id == cam_id) |
            (CountLog.camera_id.is_null() & (cam_id == 1))
        )
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(['date', 'in_count', 'out_count'])
    w.writerows(q.tuples())
    return Response(out.getvalue(), mimetype='text/csv',
                    headers={'Content-Disposition': 'attachment; filename=daily_count.csv'})


@app.route('/dashboard/print')
@login_required
def print_report():
    from peewee import fn, SQL
    from datetime import date, timedelta
    from_date = request.args.get('from', (date.today()-timedelta(days=29)).isoformat())
    to_date   = request.args.get('to',   date.today().isoformat())
    cam_id    = request.args.get('cam',  None)
    cam_id    = int(cam_id) if cam_id else None

    q = (CountLog
         .select(fn.DATE(CountLog.timestamp).alias('date'),
                 fn.SUM(CountLog.in_count).alias('ti'),
                 fn.SUM(CountLog.out_count).alias('to'))
         .where(fn.DATE(CountLog.timestamp).between(from_date, to_date))
         .group_by(fn.DATE(CountLog.timestamp))
         .order_by(SQL('date')))
    if cam_id is not None:
        q = q.where(
            (CountLog.camera_id == cam_id) |
            (CountLog.camera_id.is_null() & (cam_id == 1))
        )
    rows      = list(q.tuples())
    total_in  = sum(r[1] for r in rows)
    total_out = sum(r[2] for r in rows)
    return render_template('print_report.html',
                           rows=rows, from_date=from_date, to_date=to_date,
                           total_in=total_in, total_out=total_out)


# ── Change password (own) ─────────────────────────────────────────────────────

@app.route('/change_password', methods=['GET', 'POST'])
@login_required
def change_password():
    if request.method == 'POST':
        old_pw  = request.form['old_password']
        new_pw  = request.form['new_password']
        confirm = request.form['confirm_password']
        from werkzeug.security import check_password_hash
        if not check_password_hash(current_user.password_hash, old_pw):
            flash('ລະຫັດຜ່ານເກົ່າບໍ່ຖືກຕ້ອງ')
        elif new_pw != confirm:
            flash('ລະຫັດຜ່ານໃໝ່ບໍ່ຕົງກັນ')
        elif len(new_pw) < 4:
            flash('ລະຫັດຜ່ານໃໝ່ສັ້ນເກີນໄປ (ຢ່າງໜ້ອຍ 4 ຕົວ)')
        else:
            User.update(password_hash=generate_password_hash(new_pw)) \
                .where(User.id == current_user.id).execute()
            flash('ປ່ຽນລະຫັດຜ່ານສຳເລັດ')
            return redirect(url_for('index'))
    return render_template('change_password.html')


# ── Startup ───────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    init_db()

    # Auto-archive records older than 90 days on every startup (background)
    if os.environ.get('WERKZEUG_RUN_MAIN') != 'true':
        import threading as _th
        from archive import run as _archive_run
        _th.Thread(target=_archive_run, kwargs={'keep_days': 90}, daemon=True).start()

    is_reloader_child = os.environ.get('WERKZEUG_RUN_MAIN') == 'true'
    cameras = list(Camera.select().where(Camera.active == True).order_by(Camera.id))

    if not is_reloader_child:
        # Main process: open GUI line-picker for cameras without line config
        for cam in cameras:
            url = _url(cam.url)
            p1, p2 = load_line(cam.id, url)
            if p1 is None:
                print(f'[Startup] No line for cam {cam.id} ({cam.name}). Skipping.')

    # Start counter threads for cameras that have line configs
    if is_reloader_child or not DEBUG:
        import json as _j
        for cam in cameras:
            lp = f'line_config_{cam.id}.json'
            if os.path.exists(lp):
                with open(lp) as f:
                    cfg = _j.load(f)
                start_camera(cam.id, _url(cam.url),
                             tuple(cfg['p1']), tuple(cfg['p2']))
            else:
                print(f'[Startup] cam{cam.id} ({cam.name}): no line config — skipping')

    if DEBUG:
        try:
            app.run(debug=True, threaded=True, host='0.0.0.0', port=5000)
        finally:
            stop_all()
    else:
        from waitress import serve
        print(' * Running on http://0.0.0.0:5000 (Waitress — production mode)')
        try:
            serve(app, host='0.0.0.0', port=5000, threads=8)
        except KeyboardInterrupt:
            print('\n * Shutting down...')
        finally:
            stop_all()
