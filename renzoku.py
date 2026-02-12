import cv2
import mediapipe as mp
import numpy as np
import time
import os
import pygame
import pygame.sndarray as sndarray
import pandas as pd
from collections import deque
from pathlib import Path
import re
from datetime import datetime


mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles


FREQ_MIN   = 50.00   
FREQ_MAX   = 600.00  
WAVE_TYPE  = 'square' 
PULSE_DUTY = 0.5     
CHUNK_DUR  = 0.04     
VOLUME     = 0.5      
SMOOTH_N   = 5        

LOG_INTERVAL = 1.0

pygame.mixer.pre_init(frequency=44100, size=-16, channels=1, buffer=1024)
pygame.mixer.init()
CHANNEL = pygame.mixer.Channel(0)


_phase = 0.0
_prev_freq = None

def angle_to_freq(angle_deg):
    a = max(0.0, min(90.0, float(angle_deg)))
    return float(FREQ_MIN + (FREQ_MAX - FREQ_MIN) * (a / 90.0))

def _generate_wave_chunk(freq, phase0, duration=CHUNK_DUR, volume=VOLUME, wave_type=WAVE_TYPE, duty=PULSE_DUTY):
    sr, _, ch = pygame.mixer.get_init()
    n  = int(sr * duration)
    t  = np.arange(n, dtype=np.float32) / sr

    global _prev_freq
    if _prev_freq is None:
        _prev_freq = freq
    f_t = _prev_freq + (freq - _prev_freq) * (t / max(duration, 1e-9))
    _prev_freq = freq

    phi = phase0 + 2*np.pi * np.cumsum(f_t) / sr

    nyq = sr / 2.0
    if wave_type == 'square':
        ks = np.arange(1, int(nyq // max(freq,1.0)) + 1, 2, dtype=np.int32)
        if len(ks) == 0: ks = np.array([1], dtype=np.int32)
        wave = np.sum([(1.0/k)*np.sin(k*phi) for k in ks], axis=0)
        wave /= np.sum(1.0/ks)
    elif wave_type == 'saw':
        ks = np.arange(1, int(nyq // max(freq,1.0)) + 1, dtype=np.int32)
        if len(ks) == 0: ks = np.array([1], dtype=np.int32)
        signs = ((-1.0)**(ks+1)).astype(np.float32)
        wave = np.sum([(signs[i]/k)*np.sin(k*phi) for i,k in enumerate(ks)], axis=0)
        wave /= np.sum(np.abs(signs/ks))
    elif wave_type == 'triangle':
        ks = np.arange(1, int(nyq // max(freq,1.0)) + 1, 2, dtype=np.int32)
        if len(ks) == 0: ks = np.array([1], dtype=np.int32)
        m = (ks - 1)//2
        coeff = ((-1.0)**m) / (ks.astype(np.float32)**2)
        wave = np.sum([coeff[i]*np.sin(k*phi) for i,k in enumerate(ks)], axis=0)
        wave /= np.sum(np.abs(coeff))
    elif wave_type == 'pulse':
        d = float(np.clip(duty, 0.01, 0.99))
        phase01 = (phi / (2*np.pi)) % 1.0
        wave = np.where(phase01 < d, 1.0, -1.0).astype(np.float32)
    else:
        wave = np.sin(phi)

    fade = max(1, int(0.002 * sr))
    if fade*2 < n:
        wave[:fade]  *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        wave[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

    wave_i16 = (wave * (32767 * volume)).astype(np.int16)
    if ch == 2:
        wave_i16 = np.column_stack([wave_i16, wave_i16])

    next_phase = float(phi[-1] % (2*np.pi))
    return sndarray.make_sound(wave_i16), next_phase


FINGERS = {
    "thumb":  (1, 2, 3),
    "index":  (5, 6, 7),
    "middle": (9, 10, 11),
    "ring":   (13, 14, 15),
    "pinky":  (17, 18, 19)
}


calibration = {}

def calculate_angle(a, b, c, finger):
    a, b, c = np.array([a.x, a.y, a.z]), np.array([b.x, b.y, b.z]), np.array([c.x, c.y, c.z])
    ba = a - b
    bc = c - b
    denom = (np.linalg.norm(ba) * np.linalg.norm(bc))
    if denom == 0:
        angle = 0.0
    else:
        cos_angle = np.dot(ba, bc) / denom
        angle = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))

    if finger in calibration:
        try:
            open_a   = calibration[finger]["open"]
            closed_a = calibration[finger]["closed"]
            diff = (open_a - closed_a)
            if abs(diff) > 1e-9:
                lo, hi = (closed_a, open_a) if closed_a <= open_a else (open_a, closed_a)
                clipped = float(np.clip(angle, lo, hi))
                norm01  = (clipped - closed_a) / diff
                angle   = float(np.clip(norm01, 0.0, 1.0) * 90.0)
        except KeyError:
            pass
    return float(angle)

mp_hands = mp.solutions.hands
cap = cv2.VideoCapture(0)

def perform_calibration(state):
    print(f"--- Put your hand in {state.upper()} position for 5 seconds ---")
    angles_list = []
    with mp_hands.Hands(min_detection_confidence=0.5) as hands:
        start_time = time.time()
        while time.time() - start_time < 5:
            ret, frame = cap.read()
            if not ret:
                continue
            h, w, _ = frame.shape
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(image)

            if results.multi_hand_landmarks:
                handed = results.multi_handedness if results.multi_handedness else []
                for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style()
                    )
                    try:
                        label = handed[i].classification[0].label
                        wrist = hand_landmarks.landmark[0]
                        cv2.putText(frame, label, (int(wrist.x*w), int(wrist.y*h)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
                    except Exception:
                        pass

                    lm = hand_landmarks.landmark
                    for finger, (a_id, b_id, c_id) in FINGERS.items():
                        angle = calculate_angle(lm[a_id], lm[b_id], lm[c_id], finger)
                        angles_list.append((finger, angle))

            cv2.putText(frame, f"Calibrating: {state}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow("Calibration", frame)
            cv2.waitKey(1)

    for finger, _ in FINGERS.items():
        vals = [a for f, a in angles_list if f == finger]
        calibration.setdefault(finger, {})[state] = float(np.mean(vals)) if len(vals) else 0.0


perform_calibration("open")
perform_calibration("closed")
cv2.destroyAllWindows()


folder_path = Path.home() / "Documents"
folder_path.mkdir(parents=True, exist_ok=True)

BASE_NAME_EXCEL  = "finger_sound_data"
BASE_NAME_REPORT = "finger_sound_report"

def next_versioned_path(base_dir: Path, base_name: str, ext: str) -> Path:
    pat = re.compile(rf"^{re.escape(base_name)}_(\d{{3}})\.{re.escape(ext)}$")
    max_n = 0
    for p in base_dir.glob(f"{base_name}_*.{ext}"):
        m = pat.match(p.name)
        if m:
            try:
                n = int(m.group(1)); max_n = max(max_n, n)
            except ValueError:
                pass
    return base_dir / f"{base_name}_{max_n+1:03d}.{ext}"


data = []
avg_buf = deque(maxlen=SMOOTH_N) if SMOOTH_N > 0 else None
frame_idx = 0
note_text = ""


next_log_time = time.time() + LOG_INTERVAL


session_start = time.time()


try:
    with mp_hands.Hands(min_detection_confidence=0.5) as hands:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            h, w, _ = frame.shape

          
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(image)

            
            if results.multi_hand_landmarks:
                handed = results.multi_handedness if results.multi_handedness else []
                for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style()
                    )
                    try:
                        label = handed[i].classification[0].label
                        wrist = hand_landmarks.landmark[0]
                        cv2.putText(frame, label, (int(wrist.x*w), int(wrist.y*h)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
                    except Exception:
                        pass

            frame_idx += 1
            now = time.time()

            if results.multi_hand_landmarks:
                handed = results.multi_handedness if results.multi_handedness else []
                lm0 = results.multi_hand_landmarks[0].landmark
                angles0 = [ ]
                for finger, (a_id, b_id, c_id) in FINGERS.items():
                    angles0.append(calculate_angle(lm0[a_id], lm0[b_id], lm0[c_id], finger))
                mean_angle0 = float(np.mean(angles0))
                if avg_buf is not None:
                    avg_buf.append(mean_angle0)
                    mean_angle0 = float(np.mean(avg_buf))
                freq = angle_to_freq(mean_angle0)
                note_text = f"{WAVE_TYPE} {freq:.1f} Hz"

                
                if not CHANNEL.get_busy():
                    snd, _phase = _generate_wave_chunk(freq, _phase)
                    CHANNEL.play(snd)
                else:
                    if CHANNEL.get_queue() is None:
                        snd, _phase = _generate_wave_chunk(freq, _phase)
                        CHANNEL.queue(snd)

              
                if now >= next_log_time:
                    timestamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(now))
                    for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
                        lm = hand_landmarks.landmark
                        angles = {}
                        for finger, (a_id, b_id, c_id) in FINGERS.items():
                            angles[finger] = calculate_angle(lm[a_id], lm[b_id], lm[c_id], finger)

                        angle_list = [angles["thumb"], angles["index"], angles["middle"], angles["ring"], angles["pinky"]]
                        mean_angle = float(np.mean(angle_list))
                        freq_log   = angle_to_freq(mean_angle)

                        label = ""
                        try:
                            label = handed[i].classification[0].label  # 'Left' or 'Right'
                        except Exception:
                            pass

                        data.append([
                            frame_idx, timestamp, label,
                            angles["thumb"], angles["index"], angles["middle"], angles["ring"], angles["pinky"],
                            mean_angle, freq_log
                        ])
                 
                    while next_log_time <= now:
                        next_log_time += LOG_INTERVAL
            else:
               
                pass

         
            if note_text:
                cv2.putText(frame, note_text, (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

           
            cv2.imshow("Finger Sound (q=quit)", frame)

           
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

except KeyboardInterrupt:
    print("Program interrupted by user.")
finally:
    print(f"Data collected rows: {len(data)}")

 
    excel_path = None
    if len(data) > 0:
        excel_path = next_versioned_path(folder_path, BASE_NAME_EXCEL, "xlsx")
        df = pd.DataFrame(
            data,
            columns=[
                "Frame", "Timestamp", "Hand",
                "Thumb Angle", "Index Angle", "Middle Angle", "Ring Angle", "Pinky Angle",
                "Mean Angle", "Freq (Hz)"
            ]
        )
        print(f"Saving Excel file to: {excel_path}")
        try:
            df.to_excel(excel_path, index=False)
            print(f"Excel file saved at: {excel_path}")
        except Exception as e:
            print(f"[ERROR] Failed to save Excel: {e}")
            excel_path = None
    else:
        print("No data to save (Excel).")

   
    report_path = next_versioned_path(folder_path, BASE_NAME_REPORT, "md")
    start_str = datetime.fromtimestamp(session_start).strftime('%Y-%m-%d %H:%M:%S')
    end_str   = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    lines = []
    lines.append(f"# Finger Sound Session Report")
    lines.append("")
    lines.append(f"- **Date**: {end_str}")
    lines.append(f"- **Wave Type**: `{WAVE_TYPE}` (duty={PULSE_DUTY if WAVE_TYPE=='pulse' else 'N/A'})")
    lines.append(f"- **Angle→Freq Map**: {FREQ_MIN:.1f}–{FREQ_MAX:.1f} Hz (0–90°)")
    lines.append(f"- **Chunk**: {CHUNK_DUR:.03f} s, **Volume**: {VOLUME}, **Smoothing N**: {SMOOTH_N}")
    lines.append(f"- **Log Interval**: {LOG_INTERVAL} s")
    lines.append(f"- **Excel**: {excel_path if excel_path else 'N/A'}")
    lines.append(f"- **Session Start**: {start_str}")
    lines.append(f"- **Session End**: {end_str}")
    lines.append("")
    lines.append("## Notes")
    lines.append("- `q` to quit.")
    lines.append("- The Excel file stores per-second angles and frequency logs.")
    try:
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(f"[REPORT] Markdown saved: {report_path}")
    except Exception as e:
        print(f"[ERROR] Failed to save report: {e}")

    cap.release()
    cv2.destroyAllWindows()








