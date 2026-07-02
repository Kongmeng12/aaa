import os
import json
import shutil
from peewee import *
from flask_login import UserMixin
from datetime import datetime

db = SqliteDatabase('store.db', pragmas={
    'journal_mode': 'wal',
    'synchronous':  'normal',   # FULL→NORMAL: skip redundant fsync, safe with WAL
    'cache_size':   -32000,     # 32 MB page cache (default is 2 MB)
    'temp_store':   'memory',   # temp tables in RAM, not disk
    'busy_timeout': 5000,       # wait 5 s before "database is locked" error
})


class BaseModel(Model):
    class Meta:
        database = db


class User(UserMixin, BaseModel):
    username = CharField(unique=True)
    password_hash = CharField()
    role = CharField(default='viewer')
    created_at = DateTimeField(default=datetime.now)


class Camera(BaseModel):
    name = CharField()
    url  = CharField(default='0')
    active = BooleanField(default=True)
    created_at = DateTimeField(default=datetime.now)

    class Meta:
        table_name = 'camera'


class CountLog(BaseModel):
    timestamp  = DateTimeField(default=datetime.now)
    in_count   = IntegerField()
    out_count  = IntegerField()
    camera_id  = IntegerField(null=True)
    gender     = CharField(default='unknown')   # 'male' | 'female' | 'unknown'


class PersonEmbedding(BaseModel):
    """Persistent Re-ID store — one row per person currently (or recently) inside."""
    camera_id   = IntegerField()
    vector_json = TextField()              # JSON-encoded float32 list (576 dims)
    entry_time  = FloatField()             # unix timestamp of IN crossing
    last_seen   = FloatField()             # unix timestamp of last update
    status      = CharField(default='in')  # 'in' | 'out'
    tracker_id  = IntegerField(null=True)  # last known ByteTrack ID

    class Meta:
        table_name = 'person_embedding'


def init_db():
    with db:
        db.create_tables([User, Camera, CountLog, PersonEmbedding], safe=True)

        # Migration: add camera_id column if the column doesn't exist yet
        try:
            db.execute_sql('ALTER TABLE countlog ADD COLUMN camera_id INTEGER')
        except Exception:
            pass

        # Migration: replace snapshot_path with gender column
        try:
            db.execute_sql("ALTER TABLE countlog ADD COLUMN gender VARCHAR(10) DEFAULT 'unknown'")
        except Exception:
            pass

        # Performance indexes (idempotent — safe to run every startup)
        db.execute_sql('CREATE INDEX IF NOT EXISTS idx_cl_ts     ON countlog(timestamp)')
        db.execute_sql('CREATE INDEX IF NOT EXISTS idx_cl_cam_ts ON countlog(camera_id, timestamp)')
        db.execute_sql('CREATE INDEX IF NOT EXISTS idx_cl_gender ON countlog(gender)')

        # Migrate legacy single-camera setup → Camera row with id=1
        if not Camera.select().exists():
            url = os.environ.get('CAMERA_URL', '0')
            if os.path.exists('camera_config.json'):
                with open('camera_config.json') as f:
                    url = json.load(f).get('url', url)
            Camera.create(name='Camera 1', url=url, active=True)

        # Migrate old line_config.json → line_config_1.json
        if os.path.exists('line_config.json') and not os.path.exists('line_config_1.json'):
            shutil.copy('line_config.json', 'line_config_1.json')

        # Default admin account
        from werkzeug.security import generate_password_hash
        if not User.select().where(User.username == 'admin').exists():
            User.create(
                username='admin',
                password_hash=generate_password_hash('admin123'),
                role='admin'
            )
