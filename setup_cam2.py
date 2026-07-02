# -*- coding: utf-8 -*-
"""
setup_cam2.py  —  ຕັ້ງ Camera 2 ສໍາລັບທົດສອບ
  - ເພີ່ມ Camera 2 (abc.mp4) ໃນ DB ຖ້າຍັງບໍ່ມີ
  - ເປີດ GUI ໃຫ້ Click 2 ຈຸດ ກຳນົດ counting line
  - ບັນທຶກ line_config_2.json

Run: python setup_cam2.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))

VIDEO = os.path.join(os.path.dirname(__file__), 'As.mp4')

from models import db, Camera, init_db
init_db()
db.connect(reuse_if_open=True)

# ── 1. Add Camera 2 if not exists ─────────────────────────────────────────────
cam = Camera.get_or_none(Camera.id == 2)
if cam is None:
    cam = Camera.create(name='Camera 2 (abc.mp4)', url=VIDEO, active=True)
    print(f'[Setup] Camera 2 created  (id={cam.id})')
else:
    Camera.update(url=VIDEO, active=True).where(Camera.id == 2).execute()
    print(f'[Setup] Camera 2 updated  url={VIDEO}')

db.close()

# ── 2. Pick counting line ──────────────────────────────────────────────────────
LINE_CFG = os.path.join(os.path.dirname(__file__), 'line_config_2.json')

if os.path.exists(LINE_CFG):
    ans = input(f'line_config_2.json ມີຢູ່ແລ້ວ — ຕ້ອງການ reset ບໍ? (y/N): ').strip().lower()
    if ans != 'y':
        print('[Setup] ໃຊ້ line config ເດີມ. ສຳເລັດ.')
        sys.exit(0)

from counter import pick_line, save_line

print('[Setup] ເປີດ GUI — Click 2 ຈຸດ ວາງ counting line, Enter ຢືນຢັນ')
p1, p2 = pick_line(VIDEO)

if p1 is None:
    print('[Setup] ຍົກເລີກ — line ບໍ່ຖືກບັນທຶກ')
    sys.exit(1)

save_line(2, p1, p2)
print(f'[Setup] ບັນທຶກ line_config_2.json: {p1} -> {p2}')
print('[Setup] ສຳເລັດ! Restart app.py ເພື່ອໃຊ້ Camera 2.')
