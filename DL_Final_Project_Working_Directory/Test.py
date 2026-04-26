import os
import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
import time
from collections import deque

print("Script started")

# ==== LOAD ONNX MODEL ====
try:
    MODEL_PATH = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "Vision Module", "Models",
        "drowsiness_mobilenetv2_adaptive_fine_tune_reexported.onnx",
    )
    session = ort.InferenceSession(MODEL_PATH)
    input_name = session.get_inputs()[0].name
    print("ONNX model loaded")
except Exception as e:
    print("ONNX load failed:", e)
    session = None

# ==== MEDIAPIPE ====
try:
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
    print("MediaPipe initialized")
except Exception as e:
    print("MediaPipe failed:", e)
    face_mesh = None

# ==== LANDMARK INDEXES ====
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

# ==== FUNCTIONS ====
def compute_ear(eye):
    p1, p2, p3, p4, p5, p6 = eye
    v1 = np.linalg.norm(p2 - p6)
    v2 = np.linalg.norm(p3 - p5)
    h = np.linalg.norm(p1 - p4)
    return (v1 + v2) / (2.0 * h)

def get_head_pose(landmarks, frame_size):
    h, w = frame_size

    image_points = np.array([
        landmarks[1], landmarks[152],
        landmarks[33], landmarks[263],
        landmarks[61], landmarks[291]
    ], dtype="double")

    model_points = np.array([
        (0.0, 0.0, 0.0),
        (0.0, -63.6, -12.5),
        (-43.3, 32.7, -26.0),
        (43.3, 32.7, -26.0),
        (-28.9, -28.9, -24.1),
        (28.9, -28.9, -24.1)
    ])

    focal_length = w
    center = (w / 2, h / 2)

    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype="double")

    dist_coeffs = np.zeros((4,1))

    success, rotation_vector, _ = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs
    )

    rmat, _ = cv2.Rodrigues(rotation_vector)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

    return angles

def preprocess_eye(frame, eye_points):
    x_coords = [p[0] for p in eye_points]
    y_coords = [p[1] for p in eye_points]

    x1, x2 = int(min(x_coords)), int(max(x_coords))
    y1, y2 = int(min(y_coords)), int(max(y_coords))

    eye_crop = frame[y1:y2, x1:x2]
    if eye_crop.size == 0:
        return None

    eye_crop = cv2.resize(eye_crop, (224, 224))
    eye_crop = cv2.cvtColor(eye_crop, cv2.COLOR_BGR2RGB)
    eye_crop = eye_crop / 255.0
    eye_crop = np.transpose(eye_crop, (2, 0, 1))
    eye_crop = np.expand_dims(eye_crop, axis=0).astype(np.float32)

    return eye_crop

def draw_hud(frame, ear, blink_count, blink_rate, attention_score, pred, drowsy,
             no_blink_pen, head_pen, ml_pen, yaw, pitch):
    # Semi-transparent dark panel
    overlay = frame.copy()
    panel_x, panel_y = 10, 10
    panel_w, panel_h = 330, 240
    cv2.rectangle(overlay, (panel_x, panel_y),
                  (panel_x + panel_w, panel_y + panel_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # -- EAR --
    if ear > 0.25:
        ear_color = (60, 220, 60)
        ear_status = "Open"
    elif ear > 0.20:
        ear_color = (0, 200, 255)
        ear_status = "Partial"
    else:
        ear_color = (50, 50, 255)
        ear_status = "Closed"

    cv2.putText(frame, "EAR", (20, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    cv2.putText(frame, f"{ear:.2f}  [{ear_status}]", (70, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, ear_color, 1)

    # -- BLINK COUNT --
    rate_int = int(blink_rate)
    if 10 <= rate_int <= 20:
        blink_color = (60, 220, 60)
        blink_status = "Normal"
    elif rate_int < 5:
        blink_color = (50, 50, 255)
        blink_status = "Too Low"
    elif rate_int > 25:
        blink_color = (0, 140, 255)
        blink_status = "Too High"
    else:
        blink_color = (0, 200, 255)
        blink_status = "Low"

    cv2.putText(frame, "Blinks", (20, 74),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    cv2.putText(frame, f"{blink_count}  ({rate_int})  [{blink_status}]", (85, 74),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, blink_color, 1)

    # -- ATTENTION SCORE --
    if attention_score >= 80:
        att_color = (60, 220, 60)
        att_status = "Attentive"
    elif attention_score >= 50:
        att_color = (0, 200, 255)
        att_status = "Mild Fatigue"
    elif attention_score >= 40:
        att_color = (0, 140, 255)
        att_status = "Fatigued"
    else:
        att_color = (50, 50, 255)
        att_status = "Dangerous"

    cv2.putText(frame, "Attention", (20, 106),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    cv2.putText(frame, f"{int(attention_score)}  [{att_status}]", (105, 106),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, att_color, 1)

    # Attention bar
    bar_x, bar_y, bar_w, bar_h = 20, 115, 290, 12
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
    filled_w = int(bar_w * attention_score / 100)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled_w, bar_y + bar_h), att_color, -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (120, 120, 120), 1)

    # -- MODEL PREDICTION --
    if pred == 0:
        pred_color = (60, 220, 60)
        pred_label = "Awake"
    elif pred == 1:
        pred_color = (50, 50, 255)
        pred_label = "Drowsy"
    else:
        pred_color = (140, 140, 140)
        pred_label = "N/A"

    cv2.putText(frame, "Model", (20, 152),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    cv2.putText(frame, pred_label, (80, 152),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, pred_color, 1)

    # -- HEAD POSE DEBUG (yaw / pitch raw values) --
    cv2.putText(frame, f"Head  yaw:{yaw:+.1f}  pitch:{pitch:+.1f}", (20, 178),
                cv2.FONT_HERSHEY_SIMPLEX, 0.47, (170, 170, 170), 1)

    # -- ACTIVE PENALTIES ROW --
    # Each signal shown as colored label: green = OK, red/orange = penalising
    cv2.putText(frame, "Pen:", (20, 202),
                cv2.FONT_HERSHEY_SIMPLEX, 0.47, (180, 180, 180), 1)

    labels = [
        ("NO-BLINK" if no_blink_pen else "BLINK-OK", (50, 50, 255) if no_blink_pen else (60, 180, 60)),
        ("HEAD-TILT" if head_pen   else "HEAD-OK",   (0, 140, 255) if head_pen   else (60, 180, 60)),
        ("ML-HIGH"  if ml_pen      else "ML-OK",     (0, 100, 255) if ml_pen     else (60, 180, 60)),
        ("MICROSLEEP" if drowsy    else "EYES-OK",   (50, 50, 255) if drowsy     else (60, 180, 60)),
    ]
    x_offset = 65
    for label, color in labels:
        cv2.putText(frame, label, (x_offset, 202),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1)
        x_offset += len(label) * 8 + 6

    # -- MAIN STATUS BADGE --
    status_text = "DROWSY" if drowsy else "AWAKE"
    status_color = (50, 50, 255) if drowsy else (60, 220, 60)
    cv2.putText(frame, status_text, (20, 232),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2)

def build_metrics_window(ear, blink_count, blink_rate, attention_score, pred,
                         drowsy, no_blink_pen, head_pen, ml_pen, yaw, pitch,
                         ml_score, eye_closed_duration, fps, face_detected):
    """Build a standalone dashboard image showing all live model metrics."""
    W, H = 520, 640
    panel = np.full((H, W, 3), 20, dtype=np.uint8)

    # Header bar
    cv2.rectangle(panel, (0, 0), (W, 50), (40, 40, 40), -1)
    cv2.putText(panel, "LIVE METRICS DASHBOARD", (14, 33),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 2)
    cv2.line(panel, (0, 50), (W, 50), (80, 80, 80), 1)

    # Face detection indicator
    face_color = (60, 220, 60) if face_detected else (50, 50, 255)
    face_text = "FACE DETECTED" if face_detected else "NO FACE"
    cv2.circle(panel, (W - 110, 25), 7, face_color, -1)
    cv2.putText(panel, face_text, (W - 95, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, face_color, 1)

    y = 82

    def section(title):
        nonlocal y
        cv2.putText(panel, title, (14, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (140, 200, 255), 1)
        cv2.line(panel, (14, y + 6), (W - 14, y + 6), (60, 60, 60), 1)
        y += 26

    def row(label, value, color=(230, 230, 230)):
        nonlocal y
        cv2.putText(panel, label, (24, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)
        cv2.putText(panel, str(value), (230, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1)
        y += 24

    # -- EYE METRICS --
    section("EYE METRICS")
    if ear > 0.25:
        ear_color, ear_status = (60, 220, 60), "Open"
    elif ear > 0.20:
        ear_color, ear_status = (0, 200, 255), "Partial"
    else:
        ear_color, ear_status = (50, 50, 255), "Closed"
    row("EAR (smoothed)", f"{ear:.3f}", ear_color)
    row("Eye status", ear_status, ear_color)
    row("EAR threshold", f"{EAR_THRESHOLD:.2f}")
    row("Eye-closed duration", f"{eye_closed_duration:.2f} s",
        (50, 50, 255) if eye_closed_duration > 1.5 else
        (0, 200, 255) if eye_closed_duration > 0.4 else (230, 230, 230))
    y += 8

    # -- BLINK METRICS --
    section("BLINK METRICS")
    rate_int = int(blink_rate)
    if 10 <= rate_int <= 20:
        blink_color, blink_status = (60, 220, 60), "Normal"
    elif rate_int < 5:
        blink_color, blink_status = (50, 50, 255), "Too Low"
    elif rate_int > 25:
        blink_color, blink_status = (0, 140, 255), "Too High"
    else:
        blink_color, blink_status = (0, 200, 255), "Low"
    row("Total blinks", blink_count)
    row("Blinks / min", rate_int, blink_color)
    row("Rate status", blink_status, blink_color)
    y += 8

    # -- HEAD POSE --
    section("HEAD POSE")
    yaw_color = (50, 50, 255) if abs(yaw) > HEAD_ANGLE_THRESHOLD else (60, 220, 60)
    pitch_color = (50, 50, 255) if abs(pitch) > HEAD_ANGLE_THRESHOLD else (60, 220, 60)
    row("Yaw", f"{yaw:+.1f} deg", yaw_color)
    row("Pitch", f"{pitch:+.1f} deg", pitch_color)
    row("Angle threshold", f"{HEAD_ANGLE_THRESHOLD} deg")
    y += 8

    # -- MODEL OUTPUT --
    section("MODEL OUTPUT")
    if pred == 0:
        pred_color, pred_label = (60, 220, 60), "Awake (0)"
    elif pred == 1:
        pred_color, pred_label = (50, 50, 255), "Drowsy (1)"
    else:
        pred_color, pred_label = (140, 140, 140), "N/A"
    row("ONNX prediction", pred_label, pred_color)
    row("Heuristic ml_score",
        f"{ml_score:.3f}",
        (50, 50, 255) if ml_score > 1.0 else (60, 220, 60))
    row("ml_score threshold", "1.000")
    y += 8

    # -- ATTENTION --
    section("ATTENTION")
    if attention_score >= 80:
        att_color, att_status = (60, 220, 60), "Attentive"
    elif attention_score >= 50:
        att_color, att_status = (0, 200, 255), "Mild Fatigue"
    elif attention_score >= 40:
        att_color, att_status = (0, 140, 255), "Fatigued"
    else:
        att_color, att_status = (50, 50, 255), "Dangerous"
    row("Score", f"{attention_score:.1f} / 100", att_color)
    row("State", att_status, att_color)

    # Attention bar
    bar_x, bar_y, bar_w, bar_h = 24, y, W - 48, 14
    cv2.rectangle(panel, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                  (60, 60, 60), -1)
    filled = int(bar_w * attention_score / 100)
    cv2.rectangle(panel, (bar_x, bar_y), (bar_x + filled, bar_y + bar_h),
                  att_color, -1)
    cv2.rectangle(panel, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                  (120, 120, 120), 1)
    y += bar_h + 16

    # -- ACTIVE PENALTIES --
    section("ACTIVE PENALTIES")
    penalties = [
        ("No blink > 5s", no_blink_pen),
        ("Head tilt",     head_pen),
        ("ML score high", ml_pen),
        ("Microsleep",    drowsy),
    ]
    for label, active in penalties:
        color = (50, 50, 255) if active else (60, 180, 60)
        marker = "ON " if active else "OFF"
        cv2.putText(panel, label, (24, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)
        cv2.putText(panel, marker, (230, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1)
        y += 22
    y += 6

    # -- STATUS BADGE + FPS --
    status_text = "DROWSY" if drowsy else "AWAKE"
    status_color = (50, 50, 255) if drowsy else (60, 220, 60)
    cv2.rectangle(panel, (14, y), (W - 14, y + 42), (35, 35, 35), -1)
    cv2.rectangle(panel, (14, y), (W - 14, y + 42), status_color, 2)
    cv2.putText(panel, f"STATUS: {status_text}", (28, y + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
    cv2.putText(panel, f"FPS {fps:.1f}", (W - 110, y + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    return panel

# ==== CONFIG ====
EAR_THRESHOLD = 0.25
SEQ_LEN = 20
MIN_BLINK_DURATION = 0.05   # ignore sub-50ms dips (camera noise)
MIN_BLINK_INTERVAL  = 0.25  # minimum seconds between two counted blinks
HEAD_ANGLE_THRESHOLD = 25   # degrees; raised from 20 to reduce noise false-fires

# Per-second attention rates (time-based, not per-frame)
ATTN_BLINK_BONUS    =  2.0  # +/s when last blink was < 5s ago
ATTN_NO_BLINK_PEN   =  0.2  # -/s when no blink for > 5s
ATTN_DROWSY_PEN     =  5.0  # -/s when microsleep detected
ATTN_HEAD_PEN       =  0.3  # -/s when head tilted
ATTN_ML_PEN         =  0.5  # -/s when ml_score > 1.0

sequence   = deque(maxlen=SEQ_LEN)
ear_buffer = deque(maxlen=5)   # smoothed EAR to reduce noise blinks

blink_count = 0
blink_timestamps = deque()   # timestamps of each blink for blinks/min rate
eye_closed_start = None
attention_score = 100.0
last_blink_time = time.time()
last_frame_time = time.time()

# Display state (persists when no face detected)
ear = 0.0
pred = -1
drowsy = False
blink_rate = 0.0
yaw = 0.0
pitch = 0.0
no_blink_pen = False
head_pen = False
ml_pen = False
ml_score = 0.0
eye_closed_duration = 0.0
fps = 0.0
fps_smooth = 0.0

# ==== CAMERA ====
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
print(f"Camera opened: {cap.isOpened()}")
print(f"Backend: {cap.getBackendName()}")

time.sleep(1)  # camera warmup

if not cap.isOpened():
    print("Camera not accessible")
    exit()
else:
    print("Camera opened")

cv2.namedWindow("Driver Monitoring System", cv2.WINDOW_NORMAL)
PANEL_H = 640  # must match build_metrics_window height

print("Entering main loop...")

loop_started = False

while True:
    ret, frame = cap.read()

    if not ret:
        print("Frame not received, using blank frame")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

    if not loop_started:
        print("Loop running")
        loop_started = True

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = None
    if face_mesh:
        try:
            results = face_mesh.process(rgb)
        except Exception as e:
            print("MediaPipe runtime error:", e)

    current_time = time.time()
    dt = min(current_time - last_frame_time, 0.1)
    last_frame_time = current_time

    if dt > 0:
        fps = 1.0 / dt
        fps_smooth = fps if fps_smooth == 0 else (0.9 * fps_smooth + 0.1 * fps)

    face_detected = bool(results and results.multi_face_landmarks)

    if results and results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:

            landmarks = [(int(lm.x * w), int(lm.y * h)) for lm in face_landmarks.landmark]

            left_eye = np.array([landmarks[i] for i in LEFT_EYE_IDX])
            right_eye = np.array([landmarks[i] for i in RIGHT_EYE_IDX])

            # Smoothed EAR (reduces single-frame noise that causes false blinks)
            raw_ear = (compute_ear(left_eye) + compute_ear(right_eye)) / 2.0
            ear_buffer.append(raw_ear)
            ear = float(np.mean(ear_buffer))

            angles = get_head_pose(landmarks, (h, w))
            pitch = angles[0]
            yaw = angles[1]
            roll = angles[2]

            # Blink detection on smoothed EAR
            if ear < EAR_THRESHOLD:
                if eye_closed_start is None:
                    eye_closed_start = current_time
            else:
                if eye_closed_start is not None:
                    duration = current_time - eye_closed_start
                    # Count as blink only if: not noise (>50ms), not microsleep (<400ms),
                    # and enough time since last blink to avoid double-counts
                    if (MIN_BLINK_DURATION <= duration < 0.4 and
                            current_time - last_blink_time >= MIN_BLINK_INTERVAL):
                        blink_count += 1
                        blink_timestamps.append(current_time)
                        last_blink_time = current_time
                    eye_closed_start = None

            # Blinks/min: count only events in the past 60 s
            while blink_timestamps and current_time - blink_timestamps[0] > 60:
                blink_timestamps.popleft()
            blink_rate = len(blink_timestamps)

            drowsy = False
            if eye_closed_start is not None:
                if current_time - eye_closed_start > 1.5:
                    drowsy = True

            feature = [ear, pitch, yaw]
            sequence.append(feature)

            if len(sequence) == SEQ_LEN:
                seq = np.array(sequence)
                ear_mean = np.mean(seq[:, 0])
                ear_var = np.var(seq[:, 0])
                ml_score = 1 / (1 + np.exp(10*(ear_mean - 0.22))) + ear_var
            else:
                ml_score = 0

            # Penalty flags (used for HUD debug row)
            no_blink_pen = current_time - last_blink_time > 5
            head_pen     = abs(yaw) > HEAD_ANGLE_THRESHOLD or abs(pitch) > HEAD_ANGLE_THRESHOLD
            ml_pen       = ml_score > 1.5

            # Time-based attention updates (all rates are per second × dt)
            if no_blink_pen:
                attention_score -= ATTN_NO_BLINK_PEN * dt
            else:
                attention_score += ATTN_BLINK_BONUS * dt

            if drowsy:
                attention_score -= ATTN_DROWSY_PEN * dt

            if head_pen:
                attention_score -= ATTN_HEAD_PEN * dt

            if ml_pen:
                attention_score -= ATTN_ML_PEN * dt

            attention_score = max(0, min(100, attention_score))

            pred = -1
            if session:
                eye_input = preprocess_eye(frame, left_eye)
                if eye_input is not None:
                    try:
                        pred = int(np.argmax(session.run(None, {input_name: eye_input})[0]))
                    except Exception as e:
                        print("ONNX runtime error:", e)

    eye_closed_duration = (current_time - eye_closed_start) if eye_closed_start else 0.0

    # ==== DRAW HUD ====
    draw_hud(frame, ear, blink_count, blink_rate, attention_score, pred, drowsy,
             no_blink_pen, head_pen, ml_pen, yaw, pitch)

    # ==== LIVE METRICS PANEL ====
    metrics_panel = build_metrics_window(
        ear, blink_count, blink_rate, attention_score, pred, drowsy,
        no_blink_pen, head_pen, ml_pen, yaw, pitch,
        float(ml_score), eye_closed_duration, fps_smooth, face_detected
    )

    # ==== COMBINE VIDEO + METRICS ON ONE SCREEN ====
    fh, fw = frame.shape[:2]
    new_w = max(1, int(fw * PANEL_H / fh))
    video_resized = cv2.resize(frame, (new_w, PANEL_H))
    combined = np.hstack([video_resized, metrics_panel])

    cv2.imshow("Driver Monitoring System", combined)

    key = cv2.waitKey(1)
    if key & 0xFF == ord('q'):
        print("Exiting")
        break

cap.release()
cv2.destroyAllWindows()
