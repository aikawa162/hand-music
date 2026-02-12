import cv2
import mediapipe as mp
import numpy as np
import time
import pygame
import json
from collections import deque
import pandas as pd
from pathlib import Path
import re


TARGET_FPS = 15.0
SAMPLE_DT  = 1.0 / TARGET_FPS
HOLD_LAST  = True

SAVE_DIR   = Path("logs")
BASE_NAME  = "gesture_music"

def next_versioned_excel_path(base_dir: Path, base_name: str) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    pat = re.compile(rf"^{re.escape(base_name)}_(\d{{3}})\.xlsx$")
    max_n = 0
    for p in base_dir.glob(f"{base_name}_*.xlsx"):
        m = pat.match(p.name)
        if m:
            try:
                n = int(m.group(1))
                max_n = max(max_n, n)
            except ValueError:
                pass
    return base_dir / f"{base_name}_{max_n+1:03d}.xlsx"


FRAME_FLIP = True

NOTE_NAMES = ["DO", "re", "mi", "fa", "so", "la", "si", "do2", "rest"]
NOTE_KEYS = {
    ord('1'): 0, ord('2'): 1, ord('3'): 2, ord('4'): 3,
    ord('5'): 4, ord('6'): 5, ord('7'): 6, ord('8'): 7,
    ord('9'): 8
}

NOTE_FOLDERS = ["notes", "notes_piano", "notes_synth"]
CURRENT_FOLDER_INDEX = 0

pygame.mixer.init()
CHANNEL = pygame.mixer.Channel(0)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_style = mp.solutions.drawing_styles

WRIST = 0
HAND_LANDMARK_STYLE = mp_style.get_default_hand_landmarks_style()
HAND_CONNECTION_STYLE = mp_style.get_default_hand_connections_style()

# ========= フレーズ設定（ジェスチャ→1小節）=========
PHRASE_MAP = {
    # 例：DOジェスチャ(0)で「ド・レ・ミ・ファ」
    0: {"notes": [0, 1, 2, 3], "durations": [0.5, 0.5, 0.5, 0.5]},
    # 必要なら追加
    # 1: {"notes":[4,5,6,7], "durations":[0.5,0.5,0.5,0.5]},
}

def load_sounds(folder_name: str):
    folder = Path(folder_name)
    if not folder.exists():
        print(f"[WARN] Sound folder not found: {folder}")
        return [None] * len(NOTE_NAMES)

    sounds = []
    for name in NOTE_NAMES:
        wav_path = folder / f"{name}.wav"
        if wav_path.exists():
            try:
                snd = pygame.mixer.Sound(str(wav_path))
            except pygame.error as e:
                print(f"[BANK] Error loading {wav_path}: {e}")
                snd = None
        else:
            snd = None
        sounds.append(snd)
    return sounds

def find_available_folders():
    return [d for d in NOTE_FOLDERS if Path(d).exists() and Path(d).is_dir()]

AVAILABLE_FOLDERS = find_available_folders()
if AVAILABLE_FOLDERS:
    CURRENT_FOLDER_NAME = AVAILABLE_FOLDERS[CURRENT_FOLDER_INDEX]
    CURRENT_SOUNDS = load_sounds(CURRENT_FOLDER_NAME)
    print(f"[BANK] 使用中の音源: {CURRENT_FOLDER_NAME}")
else:
    CURRENT_FOLDER_NAME = "(no_sounds)"
    CURRENT_SOUNDS = [None] * len(NOTE_NAMES)
    print("[BANK] 音源フォルダが見つかりません。無音モードで動作します。")

def switch_folder(direction: int):
    global CURRENT_FOLDER_INDEX, CURRENT_FOLDER_NAME, CURRENT_SOUNDS
    if not AVAILABLE_FOLDERS:
        return
    CURRENT_FOLDER_INDEX = (CURRENT_FOLDER_INDEX + direction) % len(AVAILABLE_FOLDERS)
    CURRENT_FOLDER_NAME = AVAILABLE_FOLDERS[CURRENT_FOLDER_INDEX]
    CURRENT_SOUNDS = load_sounds(CURRENT_FOLDER_NAME)
    print(f"[BANK] 切替: {CURRENT_FOLDER_NAME}")


def extract_feature(landmarks):
    pts = np.array([[lm.x, lm.y] for lm in landmarks], dtype=np.float32)
    base = pts[WRIST]
    rel = pts - base
    r = np.linalg.norm(rel, axis=1)
    rmax = float(r.max()) if r.size else 1.0
    if rmax < 1e-6:
        rmax = 1.0
    rel /= rmax
    return rel.flatten()

def mirror_feature(feat_flat):
    f = feat_flat.copy().reshape(-1, 2)
    f[:, 0] *= -1.0
    return f.flatten()


gesture_db = {} 
JSON_PATH = Path("gesture_map.json")

CALIB_AVG_FRAMES = 20
MATCH_THRESH = 0.40

def save_db(path: Path):
    data = {}
    for idx, rec in gesture_db.items():
        feats = rec.get("features", [])
        data[str(idx)] = {"features": [np.asarray(f, dtype=float).tolist() for f in feats]}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def load_db(path: Path):
    gesture_db.clear()
    if not path.exists():
        print(f"[LOAD] JSON not found: {path}")
        return False
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for k, v in data.items():
        idx = int(k)
        feats = v.get("features", [])
        gesture_db[idx] = {"features": [np.array(fv, dtype=np.float32) for fv in feats]}
    print(f"[LOAD] Loaded gestures from {path}")
    return True

def match_note_with_dist(current_feature):
    if not gesture_db:
        return None, None
    cf = np.array(current_feature, dtype=np.float32)
    cf_m = mirror_feature(cf)
    best_idx, best_dist = None, 1e9
    for idx, rec in gesture_db.items():
        for tf in rec.get("features", []):
            t = np.array(tf, dtype=np.float32)
            d = min(np.linalg.norm(cf - t), np.linalg.norm(cf_m - t))
            if d < best_dist:
                best_dist, best_idx = d, idx
    if best_idx is not None and best_dist < MATCH_THRESH:
        return best_idx, best_dist
    return None, best_dist


calib_buffers = {i: deque(maxlen=CALIB_AVG_FRAMES) for i in range(len(NOTE_NAMES))}
calib_pending = None


TEMPLATE_TILE_W = 200
TEMPLATE_TILE_H = 200
playing_note_idx = None

def make_template_board():
    cols = 4
    rows = (len(NOTE_NAMES) + cols - 1) // cols
    board_h = TEMPLATE_TILE_H * rows
    board_w = TEMPLATE_TILE_W * cols
    board = np.zeros((board_h, board_w, 3), dtype=np.uint8)
    board[:] = (30, 30, 30)

    for idx, name in enumerate(NOTE_NAMES):
        r = idx // cols
        c = idx % cols
        x0 = c * TEMPLATE_TILE_W
        y0 = r * TEMPLATE_TILE_H

        if playing_note_idx is not None and idx == playing_note_idx:
            rect_color = (0, 255, 255)
            rect_thick = 3
        else:
            rect_color = (80, 80, 80)
            rect_thick = 1

        cv2.rectangle(
            board,
            (x0, y0),
            (x0 + TEMPLATE_TILE_W - 1, y0 + TEMPLATE_TILE_H - 1),
            rect_color,
            rect_thick
        )

        cv2.putText(
            board,
            f"{idx+1}:{name.upper()}",
            (x0 + 10, y0 + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            lineType=cv2.LINE_AA
        )

        feats = gesture_db.get(idx, {}).get("features", [])
        if not feats:
            cv2.putText(
                board,
                "NO TEMPLATE",
                (x0 + 30, y0 + TEMPLATE_TILE_H // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (100, 100, 255),
                2,
                lineType=cv2.LINE_AA
            )
            continue

        arr = np.array(feats, dtype=np.float32)
        mean_feat = arr.mean(axis=0)
        pts = mean_feat.reshape(-1, 2)

        center = np.array([x0 + TEMPLATE_TILE_W / 2.0, y0 + TEMPLATE_TILE_H / 1.1], dtype=np.float32)
        scale = min(TEMPLATE_TILE_W, TEMPLATE_TILE_H) * 0.65
        pts_img = center + pts * scale

        for conn in mp_hands.HAND_CONNECTIONS:
            i, j = conn
            if 0 <= i < len(pts_img) and 0 <= j < len(pts_img):
                p1 = pts_img[i]
                p2 = pts_img[j]
                spec = HAND_CONNECTION_STYLE.get(conn)
                if spec is not None:
                    color = spec.color
                    thickness = spec.thickness if spec.thickness != 0 else 2
                else:
                    color = (0, 255, 0)
                    thickness = 2
                cv2.line(
                    board,
                    (int(p1[0]), int(p1[1])),
                    (int(p2[0]), int(p2[1])),
                    color,
                    thickness,
                    lineType=cv2.LINE_AA
                )

        for i_pt, (px, py) in enumerate(pts_img):
            spec = HAND_LANDMARK_STYLE.get(i_pt)
            if spec is not None:
                color = spec.color
                radius = spec.circle_radius if spec.circle_radius > 0 else 5
                thickness = spec.thickness if spec.thickness != 0 else -1
            else:
                color = (0, 255, 0)
                radius = 5
                thickness = -1
            cv2.circle(board, (int(px), int(py)), radius, color, thickness, lineType=cv2.LINE_AA)

    return board


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[ERROR] カメラが開けませんでした。")
    raise SystemExit(1)


phrase_mode = False 


note_interval = 0.10
last_note_time = 0.0
note_text = ""


phrase_active = False
phrase_notes = []
phrase_durations = []
phrase_step = 0
phrase_next_time = 0.0


data_rows = []
recording = True
sample_idx = 0
t0_mono = None
t0_wall = None

last_note_idx = None
last_note_name = ""
last_distance = np.nan
last_hand = ""

with mp_hands.Hands(min_detection_confidence=0.5, max_num_hands=2) as hands:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if FRAME_FLIP:
            frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                    HAND_LANDMARK_STYLE,
                    HAND_CONNECTION_STYLE
                )

        frame_triggered = 0

      
        frame_hand_label = ""
        if results.multi_hand_landmarks:
            try:
                handedness = results.multi_handedness or []
                if len(handedness) > 0:
                    frame_hand_label = handedness[0].classification[0].label
            except Exception:
                frame_hand_label = ""

     
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                lm = hand_landmarks.landmark
                feat = extract_feature(lm)

                
                if calib_pending is not None:
                    calib_buffers[calib_pending].append(feat)
                    cv2.putText(
                        frame,
                        f"Calibrating {NOTE_NAMES[calib_pending].upper()} "
                        f"[{len(calib_buffers[calib_pending])}/{CALIB_AVG_FRAMES}]",
                        (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2
                    )
                    if len(calib_buffers[calib_pending]) >= CALIB_AVG_FRAMES:
                        feats = np.array(calib_buffers[calib_pending], dtype=np.float32)
                        mean_feat = feats.mean(axis=0)
                        rec = gesture_db.get(calib_pending, {"features": []})
                        rec["features"].append(mean_feat)
                        gesture_db[calib_pending] = rec
                        calib_buffers[calib_pending].clear()
                        print(f"[OK] {NOTE_NAMES[calib_pending]} にテンプレ追加 (合計 {len(gesture_db[calib_pending]['features'])})")
                        calib_pending = None

                
                note_idx, best_dist = match_note_with_dist(feat)

                if note_idx is not None:
                    playing_note_idx = note_idx
                else:
                    if not phrase_active:
                        playing_note_idx = None

                if note_idx is not None:
                    last_note_idx = note_idx
                    last_note_name = NOTE_NAMES[note_idx].upper()
                    last_distance = float(best_dist) if best_dist is not None else np.nan
                    last_hand = frame_hand_label

                    now_wall = time.time()

                  
                    if (not phrase_active) and frame_triggered == 0:
                        phrase_def = PHRASE_MAP.get(note_idx)

                      
                        if phrase_mode and (phrase_def is not None):
                            phrase_active = True
                            phrase_notes = phrase_def.get("notes", [])
                            phrase_durations = phrase_def.get("durations", [])
                            phrase_step = 0
                            phrase_next_time = now_wall  
                        else:
                            
                            if (now_wall - last_note_time) > note_interval:
                                snd = CURRENT_SOUNDS[note_idx] if (0 <= note_idx < len(CURRENT_SOUNDS)) else None
                                if snd is not None and (not pygame.mixer.get_busy()):
                                    CHANNEL.play(snd)
                                note_text = f"{CURRENT_FOLDER_NAME}: {NOTE_NAMES[note_idx].upper()}"
                                last_note_time = now_wall
                                frame_triggered = 1

                if frame_triggered == 1:
                    break

        if phrase_active and phrase_notes:
            now_wall2 = time.time()
            if now_wall2 >= phrase_next_time:
                if phrase_step >= len(phrase_notes):
                    phrase_active = False
                    phrase_notes = []
                    phrase_durations = []
                    phrase_step = 0
                else:
                    n_idx = phrase_notes[phrase_step]
                    dur = float(phrase_durations[phrase_step]) if phrase_step < len(phrase_durations) else float(note_interval)

                    if 0 <= n_idx < len(NOTE_NAMES):
                        last_note_idx = n_idx
                        last_note_name = NOTE_NAMES[n_idx].upper()
                        playing_note_idx = n_idx
                    else:
                        last_note_idx = None
                        last_note_name = ""
                        playing_note_idx = None

                    last_distance = np.nan  

                    snd = CURRENT_SOUNDS[n_idx] if (0 <= n_idx < len(CURRENT_SOUNDS)) else None
                    if snd is not None:
                        CHANNEL.play(snd)

                    note_text = f"{CURRENT_FOLDER_NAME}: {last_note_name or '(rest)'} (phrase)"

                    phrase_next_time = now_wall2 + dur
                    phrase_step += 1
                    frame_triggered = 1

        
        if recording:
            if t0_mono is None:
                t0_mono = time.monotonic()
                t0_wall = time.time()

            now_mono = time.monotonic()
            n_required = int(np.floor((now_mono - t0_mono) / SAMPLE_DT))

            while sample_idx < n_required:
                sample_idx += 1
                elapsed = sample_idx * SAMPLE_DT
                ts_wall = t0_wall + elapsed
                timestamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(ts_wall))
                sec = int(elapsed)
                frame_in_sec = (sample_idx - 1) % int(TARGET_FPS) + 1

                row = [
                    sample_idx,
                    sec,
                    frame_in_sec,
                    timestamp,
                    round(elapsed, 6),
                    CURRENT_FOLDER_NAME,
                    (last_note_name or ""),
                    (last_note_idx if last_note_idx is not None else -1),
                    last_distance,
                    1 if frame_triggered else 0,
                    (frame_hand_label or last_hand or ""),
                    "PHRASE" if phrase_mode else "SINGLE",
                ]
                data_rows.append(row)

      
        y = 28
        cv2.putText(
            frame,
            "1-9:add  s:save  l:load  c:clear  m:mode  q:quit  n:next  p:prev  ",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )
        y += 25

        bank_str = (f"Sound Bank: {CURRENT_FOLDER_NAME}  ({CURRENT_FOLDER_INDEX+1}/{len(AVAILABLE_FOLDERS)})"
                    if AVAILABLE_FOLDERS else "Sound Bank: (no sound files)")
        cv2.putText(frame, bank_str, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        y += 25

        mode_str = f"Mode: {'PHRASE' if phrase_mode else 'note'} "
        cv2.putText(frame, mode_str, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)
        y += 25

        for i, name in enumerate(NOTE_NAMES):
            n = len(gesture_db.get(i, {}).get("features", []))
            text = f"{i+1}:{name.upper()} ={n}"
            color = (0, 200, 0) if n > 0 else (0, 0, 200)
            cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            y += 22

        if note_text:
            cv2.putText(frame, note_text, (10, y + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)

        cv2.imshow("Finger Music (Always Logging, no auto-load)", frame)
        cv2.imshow("Gesture Templates (9-scale board)", make_template_board())

     
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key in NOTE_KEYS:
            idx = NOTE_KEYS[key]
            calib_buffers[idx].clear()
            calib_pending = idx
            print(f"[INFO] {NOTE_NAMES[idx].upper()} のテンプレ登録を開始")
        elif key == ord("s"):
            save_db(JSON_PATH)
            print(f"[SAVE] {JSON_PATH} に保存しました")
        elif key == ord("l"):
            ok = load_db(JSON_PATH)
            print("[LOAD] 読み込み" + ("成功" if ok else "失敗"))
        elif key == ord("c"):
            gesture_db.clear()
            for i in range(len(NOTE_NAMES)):
                calib_buffers[i].clear()
            calib_pending = None
            playing_note_idx = None
            print("[CLEAR] 登録内容を消去しました")
        elif key == ord("n"):
            switch_folder(+1)
        elif key == ord("p"):
            switch_folder(-1)
        elif key == ord("m"):
            phrase_mode = not phrase_mode
            
            if not phrase_mode:
                phrase_active = False
                phrase_notes = []
                phrase_durations = []
                phrase_step = 0
            print(f"[MODE] {'PHRASE' if phrase_mode else 'SINGLE'}")

cap.release()
cv2.destroyAllWindows()


if len(data_rows) > 0:
    log_path = next_versioned_excel_path(SAVE_DIR, BASE_NAME)
    raw_df = pd.DataFrame(
        data_rows,
        columns=[
            "Sample",
            "Sec",
            "FrameInSec",
            "Timestamp",
            "Elapsed (s)",
            "Bank",
            "Note",
            "NoteIdx",
            "Distance",
            "Triggered",
            "Hand",
            "Mode",
        ],
    )
    print(f"[SAVE] Raw Excel -> {log_path}")
    try:
        raw_df.to_excel(log_path, index=False)
        print(f"[OK] {log_path}")
    except Exception as e:
        print(f"[ERROR] Excel保存失敗: {e}")
else:
    print("[INFO] 記録データなし")













