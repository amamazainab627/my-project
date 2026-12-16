import os #create new folder
import re #
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from itertools import product
import cv2
import easyocr
from firebase_admin import db
from google.cloud.firestore_v1.base_query import FieldFilter

from firebase_service import initialize_firebase, get_firestore


# settings
CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30

SAVE_FOLDER = r"C:\ANPR\captured_plates"
SAVE_IMAGES = True
os.makedirs(SAVE_FOLDER, exist_ok=True)

ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
MIN_PLATE_LENGTH = 3
MAX_PLATE_LENGTH = 12
RESIZE_SCALE = 2.0

MIN_OCR_CONFIDENCE = 0.45
HIGH_CONFIDENCE = 0.85
FUZZY_MIN_CONFIDENCE = 0.55
FUZZY_ENABLED = True

PLATE_ASPECT_MIN = 1.5
PLATE_ASPECT_MAX = 6.0
PLATE_MIN_AREA_RATIO = 0.03
PLATE_MAX_AREA_RATIO = 0.90

FRAMES_PER_SCAN = 3
FRAME_DELAY = 0.08
MIN_VOTES = 2

SCAN_INTERVAL = 1.5
MATCHED_COOLDOWN = 10
NOT_MATCHED_COOLDOWN = 4
GATE_OPEN_SECONDS = 5

VALID_STATUSES = {"reserved", "active"}
PAID_STATUSES = {"successful", "paid", "success", "done"}

# sensor / timer settings 
SENSOR_ACTIVE_VALUES = {"occupied", "active"}   # sensor values that count as "car parked"
SENSOR_POLL_SECONDS = 1.0                       # how often the sensor is checked
SENSOR_CONFIRM_SECONDS = 2.0                    # sensor must stay active this long
PENDING_TIMEOUT_SECONDS = 30 * 60               # max wait for sensor after gate opens

#  skip settings 
EMPTY_SCANS_TO_CLEAR_SKIP = 3                   # empty scans before skip list is cleared

#  screen settings 
WINDOW_NAME = "Park Nova - ANPR Entry"
TOP_BAR_HEIGHT = 50
PANEL_HEIGHT = 150
PANEL_MARGIN = 20
BUTTON_WIDTH = 240
BUTTON_HEIGHT = 60

CONFUSION_PAIRS = {
    "0": "O", "O": "0",
    "1": "I", "I": "1",
    "2": "Z", "Z": "2",
    "5": "S", "S": "5",
    "8": "B", "B": "8",
}
MAX_VARIANTS = 64

SLOT_KEY_MAP = {"slot a": "slot1", "slot b": "slot2", "slot c": "slot3"}

RESULT_TEXT = {
    "MATCHED": "ENTRY ALLOWED - GATE OPEN",
    "EXPIRED": "ENTRY DENIED - EXPIRED",
    "PAYMENT_REQUIRED": "ENTRY DENIED - PAYMENT REQUIRED",
    "NO_RESERVATION": "ENTRY DENIED - NO RESERVATION",
    "INVALID_STATUS": "ENTRY DENIED - INVALID",
    "INVALID_RESERVATION": "ENTRY DENIED - INVALID",
    "LOW_CONFIDENCE": "UNCLEAR - RESCANNING",
    "INCONCLUSIVE": "UNCLEAR - RESCANNING",
    "WAITING": "READY - SHOW A PLATE",
    "ERROR": "SYSTEM ERROR",
}


@dataclass
class AppState:
    last_plate: str = ""
    last_lookup: str = ""
    last_confidence: float = 0.0
    last_result: str = "WAITING"
    last_message: str = ""
    busy: bool = False
    recent: dict = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    # gates already opened, waiting for sensor: {documentId: {...}}
    pending: dict = field(default_factory=dict)
    pending_lock: threading.Lock = field(default_factory=threading.Lock)
    # a scan was requested by button or S key
    click_scan: bool = False
    # plates to ignore until a new plate appears
    skip_plates: list = field(default_factory=list)
    empty_scans: int = 0
    button_rect: tuple = (0, 0, 0, 0)


# ---------- terminal output ----------
_last_line = {"text": ""}


def say(text):
    if text != _last_line["text"]:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {text}")
        _last_line["text"] = text


#  camera 
class CameraStream:
    def __init__(self, index, width, height, fps):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame = None
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def update(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = frame
            else:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def release(self):
        self.running = False
        self.thread.join(timeout=1)
        self.cap.release()


#  plate reading 
def clean_text(text):
    return re.sub(r"[^A-Z0-9]", "", str(text).upper())


def find_plate_area(roi):
    if roi is None or roi.size == 0:
        return roi, False

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    edges = cv2.Canny(gray, 30, 200)
    edges = cv2.dilate(edges, None, iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    roi_h, roi_w = roi.shape[:2]
    roi_area = roi_h * roi_w
    best = None
    best_area = 0

    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if h == 0:
            continue
        area = w * h
        aspect = w / float(h)
        if area < roi_area * PLATE_MIN_AREA_RATIO:
            continue
        if area > roi_area * PLATE_MAX_AREA_RATIO:
            continue
        if not (PLATE_ASPECT_MIN <= aspect <= PLATE_ASPECT_MAX):
            continue
        if area > best_area:
            best_area = area
            best = (x, y, w, h)

    if best is None:
        return roi, False

    x, y, w, h = best
    pad_x = int(w * 0.04)
    pad_y = int(h * 0.08)
    crop = roi[max(0, y - pad_y):min(roi_h, y + h + pad_y),
               max(0, x - pad_x):min(roi_w, x + w + pad_x)]
    if crop.size == 0:
        return roi, False
    return crop, True


def prepare_image(image):
    if image is None or image.size == 0:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=RESIZE_SCALE, fy=RESIZE_SCALE, interpolation=cv2.INTER_CUBIC)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gray = cv2.medianBlur(gray, 3)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def split_item(item):
    if len(item) == 3:
        box, text, conf = item
    else:
        box = None
        text, conf = item
    return box, clean_text(text), float(conf)


def length_ok(text):
    return MIN_PLATE_LENGTH <= len(text) <= MAX_PLATE_LENGTH


def read_with_recognize(reader, image):
    found = []
    try:
        for item in reader.recognize(image, allowlist=ALLOWLIST, detail=1):
            _, text, conf = split_item(item)
            if length_ok(text):
                found.append((text, conf))
    except Exception as e:
        print("Read error:", e)
    return found


def read_with_readtext(reader, image):
    found = []
    pieces = []
    try:
        items = reader.readtext(image, allowlist=ALLOWLIST, detail=1, paragraph=False)
    except Exception as e:
        print("Read error:", e)
        return found

    for item in items:
        box, text, conf = split_item(item)
        if not text:
            continue
        pieces.append((box, text, conf))
        if length_ok(text):
            found.append((text, conf))

    # join pieces from left to right as one plate
    if len(pieces) > 1:
        pieces.sort(key=lambda p: p[0][0][0] if p[0] is not None else 0)
        joined = "".join(p[1] for p in pieces)
        total = sum(len(p[1]) for p in pieces)
        avg_conf = sum(p[2] * len(p[1]) for p in pieces) / total
        if length_ok(joined):
            found.append((joined, avg_conf))
    return found


def read_plate(reader, crop, is_tight):
    image = prepare_image(crop)
    if image is None:
        return "", 0.0, None

    found = []
    if is_tight:
        found = read_with_recognize(reader, image)

    weak = not found or max(c for _, c in found) < MIN_OCR_CONFIDENCE
    if weak:
        found += read_with_readtext(reader, image)

    if not found:
        return "", 0.0, image

    text, conf = max(found, key=lambda x: x[1] * min(len(x[0]), 6) / 6)
    return text, conf, image


def take_frames(camera, roi, count, delay):
    x1, y1, x2, y2 = roi
    crops = []
    for i in range(count):
        frame = camera.read()
        if frame is not None:
            crop = frame[y1:y2, x1:x2]
            if crop.size > 0:
                crops.append(crop)
        if i < count - 1:
            time.sleep(delay)
    return crops


def edit_distance(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def allowed_distance(text):
    return 1 if len(text) <= 5 else 2


def vote_plate(readings):
    if not readings:
        return "", 0.0

    groups = []
    for text, conf in readings:
        for g in groups:
            if edit_distance(text, g["text"]) <= allowed_distance(g["text"]):
                g["items"].append((text, conf))
                if conf > g["conf"]:
                    g["text"], g["conf"] = text, conf
                break
        else:
            groups.append({"text": text, "conf": conf, "items": [(text, conf)]})

    best = max(groups, key=lambda g: (len(g["items"]), sum(c for _, c in g["items"])))
    if len(best["items"]) >= MIN_VOTES or best["conf"] >= HIGH_CONFIDENCE:
        return best["text"], best["conf"]
    return "", 0.0


# skip list 
def skip_current_plate(state):
    """Remember the current plate so the next scan ignores it."""
    with state.lock:
        for p in (state.last_plate, state.last_lookup):
            if p and p != "Not Detected" and p not in state.skip_plates:
                state.skip_plates.append(p)
        state.last_plate = ""
        state.last_lookup = ""
        state.last_confidence = 0.0
        state.last_result = "WAITING"
        state.last_message = "Previous plate skipped. Show a new plate."
        state.empty_scans = 0


def is_skipped(state, plate):
    with state.lock:
        skip = list(state.skip_plates)
    return any(edit_distance(plate, s) <= allowed_distance(s) for s in skip)


#  reservation matching
def make_variants(plate):
    positions = [i for i, ch in enumerate(plate) if ch in CONFUSION_PAIRS]
    variants = {plate}
    options = [[plate[i], CONFUSION_PAIRS[plate[i]]] for i in positions]
    for n, combo in enumerate(product(*options)):
        if n >= MAX_VARIANTS:
            break
        chars = list(plate)
        for pos, ch in zip(positions, combo):
            chars[pos] = ch
        variants.add("".join(chars))
    return variants


def fix_confused_characters(candidates, plate):
    variants = make_variants(plate)
    variants.discard(plate)
    matches = [c for c in candidates if c["plate"] in variants]
    if len(matches) == 1:
        return matches[0]
    return None


def get_live_reservations(firestore_db):
    candidates = []
    try:
        query = firestore_db.collection("reservations").where(
            filter=FieldFilter("status", "in", list(VALID_STATUSES))
        )
        for doc in query.stream():
            data = doc.to_dict()
            paid = str(data.get("paymentStatus", "")).lower().strip()
            if paid != "" and paid not in PAID_STATUSES:
                continue
            plate = clean_text(data.get("vehiclePlate", data.get("plateNumber", "")))
            if plate:
                candidates.append({"documentId": doc.id, "data": data, "plate": plate})
        return candidates, None
    except Exception as e:
        return [], str(e)


def to_match(candidate):
    return {"documentId": candidate["documentId"], "data": candidate["data"]}


def match_reservation(candidates, plate, conf):
    exact = [c for c in candidates if c["plate"] == plate]
    if exact:
        return [to_match(c) for c in exact], plate

    fixed = fix_confused_characters(candidates, plate)
    if fixed:
        say(f"Corrected plate {plate} -> {fixed['plate']}")
        return [to_match(fixed)], fixed["plate"]

    if FUZZY_ENABLED and conf >= FUZZY_MIN_CONFIDENCE:
        limit = allowed_distance(plate)
        close = [c for c in candidates if edit_distance(plate, c["plate"]) <= limit]
        if len(close) == 1:
            say(f"Close match {plate} -> {close[0]['plate']}")
            return [to_match(close[0])], close[0]["plate"]

    return [], plate


def parse_time(value):
    if value is None:
        return None
    try:
        if isinstance(value, datetime):
            return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        if hasattr(value, "to_datetime"):
            return parse_time(value.to_datetime())
        if isinstance(value, (int, float)):
            v = float(value)
            return datetime.fromtimestamp(v / 1000 if v > 1e11 else v, tz=timezone.utc)
        if isinstance(value, str):
            s = value.strip()
            if s.isdigit():
                return parse_time(int(s))
            return parse_time(datetime.fromisoformat(s.replace("Z", "+00:00")))
    except Exception:
        return None
    return None


def check_reservation(data, rid, now):
    status = str(data.get("status", "")).lower().strip()
    paid = str(data.get("paymentStatus", "")).lower().strip()

    if paid != "" and paid not in PAID_STATUSES:
        return {"result": "PAYMENT_REQUIRED", "reservationId": rid, "message": "Payment not successful."}
    if status in {"expired", "cancelled", "canceled", "completed"}:
        return {"result": "EXPIRED", "reservationId": rid, "message": f"Reservation is {status}."}
    if status not in VALID_STATUSES:
        return {"result": "INVALID_STATUS", "reservationId": rid, "message": f"Invalid status: {status}"}

    expiry = parse_time(data.get("expiresAt"))
    if expiry is None:
        return {"result": "INVALID_RESERVATION", "reservationId": rid, "message": "Expiry time missing."}
    if now >= expiry:
        return {"result": "EXPIRED", "reservationId": rid, "message": "Reservation time is over."}
    return {"result": "MATCHED", "reservationId": rid, "message": "Valid reservation."}


FAIL_ORDER = {"PAYMENT_REQUIRED": 0, "INVALID_RESERVATION": 1, "INVALID_STATUS": 2, "EXPIRED": 3}


def validate_reservation(reservations, plate):
    empty = {"result": "NO_RESERVATION", "reservationId": "", "message": f"No reservation for {plate}.",
             "documentId": "", "data": None}
    if not reservations:
        return empty

    now = datetime.now(timezone.utc)
    worst = None
    for r in reservations:
        data = r["data"]
        rid = data.get("reservationId", r["documentId"])
        if clean_text(data.get("vehiclePlate", data.get("plateNumber", ""))) != plate:
            continue
        out = check_reservation(data, rid, now)
        out["documentId"] = r["documentId"]
        out["data"] = data
        if out["result"] == "MATCHED":
            return out
        if worst is None or FAIL_ORDER.get(out["result"], 99) < FAIL_ORDER.get(worst["result"], 99):
            worst = out
    return worst or empty


# slot / sensor helpers
def find_slot_key(slot_name):
    if not slot_name:
        return None
    try:
        slots = db.reference("parking").get()
        if not slots:
            return None
        target = " ".join(str(slot_name).lower().split())
        for key, value in slots.items():
            if isinstance(value, dict):
                name = " ".join(str(value.get("name", "")).lower().split())
                if name == target:
                    return key
    except Exception as e:
        print("Slot lookup failed:", e)
    return None


def resolve_slot_key(slot_name):
    if not slot_name:
        return None
    key = find_slot_key(slot_name)
    if key is None:
        name = str(slot_name).strip().lower()
        key = SLOT_KEY_MAP.get(name, name.replace(" ", ""))
    return key


def get_slot_status(slot_key):
    """Return the sensor status as a string, or None."""
    try:
        value = db.reference(f"parking/{slot_key}/status").get()
        if value is None:
            return None
        return str(value)
    except Exception as e:
        print("Sensor read failed:", e)
        return None


def set_slot_reservation(slot_key, rid):
    # the sensor owns "status"; we only write the reservation id
    try:
        db.reference(f"parking/{slot_key}").update({"reservationId": rid})
    except Exception as e:
        print("Slot update failed:", e)


# firebase actions 
def get_duration_minutes(data):
    try:
        minutes = int(float(data.get("durationMinutes") or 0))
    except Exception:
        minutes = 0
    if minutes > 0:
        return minutes

    for key in ("durationHours", "duration"):
        try:
            hours = float(data.get(key) or 0)
        except Exception:
            hours = 0
        if hours > 0:
            return int(round(hours * 60))
    return 60


def start_parking_session(firestore_db, doc_id, data):
    minutes = get_duration_minutes(data)
    now = datetime.now(timezone.utc)
    try:
        firestore_db.collection("reservations").document(doc_id).set(
            {
                "status": "parking",
                "entryTime": now,
                "parkingStart": now,
                "parkingExpiresAt": now + timedelta(minutes=minutes),
                "durationMinutes": minutes,
            },
            merge=True,
        )
        return True
    except Exception as e:
        print("Could not start parking:", e)
        return False


def mark_gate_opened(firestore_db, doc_id):
    # record only  status stays "reserved", timer is not started
    try:
        firestore_db.collection("reservations").document(doc_id).set(
            {"gateOpenedAt": datetime.now(timezone.utc)},
            merge=True,
        )
    except Exception as e:
        print("Could not save gate time:", e)


def open_entry_gate(rid):
    try:
        db.reference("hardware/entryGate").update({
            "gate": "open",
            "status": "open",
            "reservationId": rid,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "openSeconds": GATE_OPEN_SECONDS,
        })
        return True
    except Exception as e:
        print("Gate command failed:", e)
        return False


def close_entry_gate():
    try:
        db.reference("hardware/entryGate").update({
            "gate": "closed",
            "status": "closed",
            "reservationId": "",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
    except Exception as e:
        print("Gate close failed:", e)


_last_sent = {"value": None}


def send_result(result, plate, conf, rid, msg):
    value = (result, plate, rid, msg)
    if value == _last_sent["value"]:
        return
    _last_sent["value"] = value
    try:
        db.reference("hardware/Anpr").update({
            "result": result,
            "confidence": round(float(conf), 3),
            "detectedPlate": plate,
            "reservationId": rid,
            "message": msg,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
    except Exception as e:
        print("Result upload failed:", e)


#  sensor watcher (parking timer starts here) 
def add_pending(state, doc_id, rid, data):
    slot_name = data.get("slotName", "")
    with state.pending_lock:
        state.pending[doc_id] = {
            "rid": rid,
            "data": data,
            "slot_name": slot_name,
            "slot_key": None,
            "opened_at": time.time(),
            "seen_free": False,      # slot must be seen free first
            "active_since": None,    # when the sensor became active
        }


def remove_pending(state, doc_id):
    with state.pending_lock:
        state.pending.pop(doc_id, None)


def is_pending(state, doc_id):
    with state.pending_lock:
        return doc_id in state.pending


def check_pending(firestore_db, state, doc_id, p):
    now = time.time()

    # waited too long for the sensor
    if now - p["opened_at"] > PENDING_TIMEOUT_SECONDS:
        say(f"Reservation {p['rid']}: sensor never became active, stop waiting")
        remove_pending(state, doc_id)
        return

    # reservation expired while waiting
    expiry = parse_time(p["data"].get("expiresAt"))
    if expiry is not None and datetime.now(timezone.utc) >= expiry:
        say(f"Reservation {p['rid']}: expired, timer will not start")
        remove_pending(state, doc_id)
        return

    # no slot name means no sensor to watch, start the timer now
    if not p["slot_name"]:
        say(f"Reservation {p['rid']}: no slotName, starting timer now")
        if start_parking_session(firestore_db, doc_id, p["data"]):
            remove_pending(state, doc_id)
        return

    if p["slot_key"] is None:
        p["slot_key"] = resolve_slot_key(p["slot_name"])
        if p["slot_key"] is None:
            return

    status = get_slot_status(p["slot_key"])
    if status is None:
        return

    active = status.lower().strip() in SENSOR_ACTIVE_VALUES

    if not active:
        p["seen_free"] = True
        p["active_since"] = None
        return

    # sensor was already active before we saw it free: old status, ignore
    if not p["seen_free"]:
        return

    if p["active_since"] is None:
        p["active_since"] = now
        return

    # sensor must stay active, so a passing car is ignored
    if now - p["active_since"] < SENSOR_CONFIRM_SECONDS:
        return

    # make sure the reservation was not cancelled
    try:
        snap = firestore_db.collection("reservations").document(doc_id).get()
        current = snap.to_dict() or {}
    except Exception as e:
        print("Reservation read failed:", e)
        return

    current_status = str(current.get("status", "")).lower().strip()
    if current_status not in VALID_STATUSES:
        say(f"Reservation {p['rid']}: status is '{current_status}', timer will not start")
        remove_pending(state, doc_id)
        return

    if start_parking_session(firestore_db, doc_id, current):
        set_slot_reservation(p["slot_key"], p["rid"])
        say(f"Reservation {p['rid']}: sensor active -> parking timer START")
        remove_pending(state, doc_id)


def sensor_watcher(firestore_db, state, stop_event):
    while not stop_event.is_set():
        with state.pending_lock:
            items = list(state.pending.items())
        for doc_id, p in items:
            try:
                check_pending(firestore_db, state, doc_id, p)
            except Exception as e:
                print("Watcher error:", e)
        stop_event.wait(SENSOR_POLL_SECONDS)


# screen 
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
YELLOW = (0, 255, 255)
GREEN = (0, 255, 0)
ORANGE = (0, 165, 255)
RED = (0, 0, 255)


def shade(frame, x1, y1, x2, y2, alpha=0.65):
    """Draw a dark see-through box so text is easy to read."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def get_button_rect(w, h):
    x1 = PANEL_MARGIN + 20
    y1 = h - PANEL_MARGIN - PANEL_HEIGHT + (PANEL_HEIGHT - BUTTON_HEIGHT) // 2
    return (x1, y1, x1 + BUTTON_WIDTH, y1 + BUTTON_HEIGHT)


def result_color(result):
    if result == "MATCHED":
        return GREEN
    if result in ("LOW_CONFIDENCE", "INCONCLUSIVE", "WAITING"):
        return ORANGE
    return RED


def draw_scan_button(frame, rect, busy):
    x1, y1, x2, y2 = rect
    fill = (0, 120, 200) if busy else (0, 160, 0)
    label = "SCANNING..." if busy else "SCAN NEW PLATE"
    cv2.rectangle(frame, (x1, y1), (x2, y2), fill, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), WHITE, 2)
    (tw, th), _ = cv2.getTextSize(label, FONT, 0.7, 2)
    tx = x1 + ((x2 - x1) - tw) // 2
    ty = y1 + ((y2 - y1) + th) // 2
    cv2.putText(frame, label, (tx, ty), FONT, 0.7, WHITE, 2)


def draw_ui(frame, roi, info, waiting, button_rect):
    h, w = frame.shape[:2]
    plate, conf, result, msg, busy = info

    # top bar
    shade(frame, 0, 0, w, TOP_BAR_HEIGHT)
    cv2.putText(frame, "PARK NOVA - ANPR ENTRY", (20, 34), FONT, 0.8, WHITE, 2)
    hint = "S / Click SCAN = New plate | Q = Quit"
    (tw, _), _ = cv2.getTextSize(hint, FONT, 0.6, 2)
    cv2.putText(frame, hint, (w - tw - 20, 32), FONT, 0.6, YELLOW, 2)

    # plate box
    x1, y1, x2, y2 = roi
    cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 3)
    cv2.putText(frame, "Place plate inside box", (x1, y1 - 12), FONT, 0.7, GREEN, 2)

    # bottom status panel
    px1, py1 = PANEL_MARGIN, h - PANEL_MARGIN - PANEL_HEIGHT
    px2, py2 = w - PANEL_MARGIN, h - PANEL_MARGIN
    shade(frame, px1, py1, px2, py2)
    draw_scan_button(frame, button_rect, busy)

    tx = button_rect[2] + 40
    text = RESULT_TEXT.get(result, "PLATE NOT DETECTED")
    cv2.putText(frame, text, (tx, py1 + 38), FONT, 0.9, result_color(result), 2)
    shown = plate if plate else "-"
    cv2.putText(frame, f"Plate: {shown}     Confidence: {conf:.2f}",
                (tx, py1 + 78), FONT, 0.8, YELLOW, 2)
    if msg:
        cv2.putText(frame, str(msg)[:95], (tx, py1 + 112), FONT, 0.6, WHITE, 1)
    if waiting:
        cv2.putText(frame, f"Waiting for sensor: {waiting}",
                    (tx, py1 + 140), FONT, 0.6, ORANGE, 2)


def on_mouse(event, x, y, flags, state):
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    x1, y1, x2, y2 = state.button_rect
    if x1 <= x <= x2 and y1 <= y <= y2:
        state.click_scan = True


#  scan 
def set_state(state, plate, conf, result, msg):
    with state.lock:
        state.last_plate = plate
        state.last_confidence = conf
        state.last_result = result
        state.last_message = msg


def save_images(crop, image):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cv2.imwrite(os.path.join(SAVE_FOLDER, f"plate_{stamp}.jpg"), crop)
    if image is not None:
        cv2.imwrite(os.path.join(SAVE_FOLDER, f"processed_{stamp}.jpg"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


def read_from_camera(reader, camera, roi):
    crops = take_frames(camera, roi, FRAMES_PER_SCAN, FRAME_DELAY)
    if not crops:
        return None, "", 0.0

    readings = []
    saved = {}
    for crop in crops:
        area, is_tight = find_plate_area(crop)
        text, conf, image = read_plate(reader, area, is_tight)
        if text:
            readings.append((text, conf))
            if text not in saved or conf > saved[text][2]:
                saved[text] = (area, image, conf)

    plate, conf = vote_plate(readings)
    if SAVE_IMAGES and plate in saved:
        save_images(saved[plate][0], saved[plate][1])
    return True, plate, conf


def open_gate_for(firestore_db, state, validation):
    """Open the gate. The timer starts later, when the sensor goes active."""
    data = validation["data"]
    rid = validation["reservationId"]
    doc_id = validation["documentId"]

    if not open_entry_gate(rid):
        return "ERROR", "Gate command failed. Gate stays closed."

    mark_gate_opened(firestore_db, doc_id)
    add_pending(state, doc_id, rid, data)
    return "MATCHED", (f"Entry allowed. Gate open for {GATE_OPEN_SECONDS} seconds. "
                       f"Timer starts when the sensor is active.")


def process_scan(reader, firestore_db, camera, roi, state, force=False):
    try:
        got_frames, plate, conf = read_from_camera(reader, camera, roi)

        if got_frames is None:
            set_state(state, "Not Detected", 0.0, "INCONCLUSIVE", "Camera frame not available.")
            say("Camera frame not available")
            return

        if not plate:
            # no plate for a few scans means the old car left
            with state.lock:
                state.empty_scans += 1
                if state.empty_scans >= EMPTY_SCANS_TO_CLEAR_SKIP:
                    state.skip_plates.clear()
            msg = "Plate not clear. Keep it inside the box, use better light."
            set_state(state, "Not Detected", 0.0, "INCONCLUSIVE", msg)
            send_result("INCONCLUSIVE", "", 0.0, "", msg)
            say("No plate found")
            return

        with state.lock:
            state.empty_scans = 0

        # ignore the plate that was skipped by the SCAN button
        if is_skipped(state, plate):
            set_state(state, "", 0.0, "WAITING", "Skipped previous plate. Show a new plate.")
            say(f"Plate {plate} skipped (old plate)")
            return

        # a different plate appeared, so the skip list is no longer needed
        with state.lock:
            state.skip_plates.clear()

        if conf < MIN_OCR_CONFIDENCE:
            msg = f"Confidence {conf:.2f} is too low."
            set_state(state, plate, conf, "LOW_CONFIDENCE", msg)
            send_result("LOW_CONFIDENCE", plate, conf, "", msg)
            say(f"Plate {plate} read weakly ({conf * 100:.0f}%), rescanning")
            return

        now = time.time()
        # manual scan ignores the cooldown
        if not force:
            last = state.recent.get(plate)
            if last is not None:
                seen_at, was_matched = last
                wait = MATCHED_COOLDOWN if was_matched else NOT_MATCHED_COOLDOWN
                if now - seen_at < wait:
                    return

        live, error = get_live_reservations(firestore_db)
        if error:
            msg = f"Firestore error: {error}"
            set_state(state, plate, conf, "ERROR", msg)
            send_result("ERROR", plate, conf, "", msg)
            say("Could not read reservations from Firestore")
            return

        reservations, lookup_plate = match_reservation(live, plate, conf)
        validation = validate_reservation(reservations, lookup_plate)
        result = validation["result"]
        rid = validation["reservationId"]
        msg = validation["message"]

        if result == "NO_RESERVATION" and not live:
            msg += " No active paid reservations right now."

        if result == "MATCHED":
            # do not open the gate twice for the same reservation
            if is_pending(state, validation["documentId"]):
                msg = "Gate already opened for this reservation. Waiting for sensor."
            else:
                result, msg = open_gate_for(firestore_db, state, validation)

        # save cooldown for both the read plate and the matched plate
        stamp = (time.time(), result == "MATCHED")
        state.recent[plate] = stamp
        state.recent[lookup_plate] = stamp

        with state.lock:
            state.last_lookup = lookup_plate

        set_state(state, plate, conf, result, msg)
        send_result(result, plate, conf, rid, msg)
        say(f"Plate {plate} ({conf * 100:.0f}%) -> {RESULT_TEXT.get(result, result)}")

    except Exception as e:
        set_state(state, "", 0.0, "ERROR", f"Unexpected error: {e}")
        send_result("ERROR", "", 0.0, "", str(e))
        print("Error:", e)
    finally:
        with state.lock:
            state.busy = False


# ---------- startup ----------
def load_reader():
    try:
        return easyocr.Reader(["en"], gpu=False, quantize=True)
    except TypeError:
        return easyocr.Reader(["en"], gpu=False)


def main():
    print("=== PARK NOVA - ANPR ENTRY ===")

    try:
        initialize_firebase()
        firestore_db = get_firestore()
        print("Firebase connected")
    except Exception as e:
        print("Firebase error:", e)
        return

    close_entry_gate()

    print("Loading OCR, please wait...")
    try:
        reader = load_reader()
    except Exception as e:
        print("OCR error:", e)
        return

    try:
        camera = CameraStream(CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS)
    except RuntimeError as e:
        print("Camera error:", e)
        return

    print("Ready. Click SCAN NEW PLATE or press S to scan a new plate, Q to quit.\n")

    state = AppState()
    last_scan = 0.0

    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse, state)

    stop_event = threading.Event()
    threading.Thread(
        target=sensor_watcher,
        args=(firestore_db, state, stop_event),
        daemon=True,
    ).start()

    try:
        while True:
            frame = camera.read()
            if frame is None:
                time.sleep(0.01)
                continue

            h, w = frame.shape[:2]
            roi = (int(w * 0.25), int(h * 0.38), int(w * 0.75), int(h * 0.62))
            state.button_rect = get_button_rect(w, h)

            with state.lock:
                info = (state.last_plate, state.last_confidence,
                        state.last_result, state.last_message, state.busy)
            with state.pending_lock:
                waiting = len(state.pending)

            display = frame.copy()
            draw_ui(display, roi, info, waiting, state.button_rect)
            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                state.click_scan = True

            now = time.time()
            manual_scan = state.click_scan
            auto_scan = (now - last_scan) >= SCAN_INTERVAL
            if not (auto_scan or manual_scan):
                continue

            with state.lock:
                if state.busy:
                    # a manual request stays queued until the current scan ends
                    continue
                state.busy = True

            if manual_scan:
                state.click_scan = False
                skip_current_plate(state)
            last_scan = now

            threading.Thread(
                target=process_scan,
                args=(reader, firestore_db, camera, roi, state, manual_scan),
                daemon=True,
            ).start()
    finally:
        stop_event.set()
        camera.release()
        cv2.destroyAllWindows()
        print("\nStopped.")


if __name__ == "__main__":
    main()