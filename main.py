import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time
import csv
from collections import deque

# ================= CONFIG =================
SMOOTHING = 5
CLICK_DISTANCE = 40
RIGHT_CLICK_DISTANCE = 35
SCROLL_DISTANCE = 35
MOVE_SPEED = 1.1

LOG_FILE = "gesture_log.csv"

# =========================================
pyautogui.FAILSAFE = False
screen_w, screen_h = pyautogui.size()

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# Ganti input kamera
cap = cv2.VideoCapture(1)

# buffer untuk smoothing
x_buffer = deque(maxlen=SMOOTHING)
y_buffer = deque(maxlen=SMOOTHING)

def get_distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

# Init CSV log
with open(LOG_FILE, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "timestamp",
        "fps",
        "latency_ms",
        "brightness",
        "hand_detected",
        "gesture",
        "pinch_distance",
        "right_pinch_distance",
        "scroll_distance",
        "cursor_x",
        "cursor_y"
    ])

with mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    max_num_hands=1
) as hands:

    left_clicked = False
    right_clicked = False

    prev_time = time.time()

    while True:

        frame_start_time = time.time()

        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # Brightness untuk analisis pencahayaan
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = np.mean(gray)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        gesture = "NONE"
        hand_detected = False

        cursor_x, cursor_y = 0, 0
        pinch_dist = 0
        right_pinch_dist = 0
        scroll_dist = 0

        if result.multi_hand_landmarks:

            hand_detected = True

            for hand in result.multi_hand_landmarks:

                lm = hand.landmark

                index_tip = (int(lm[8].x * w), int(lm[8].y * h))
                thumb_tip = (int(lm[4].x * w), int(lm[4].y * h))
                middle_tip = (int(lm[12].x * w), int(lm[12].y * h))

                # ================= MOVE =================
                x = np.interp(index_tip[0], [0, w], [0, screen_w])
                y = np.interp(index_tip[1], [0, h], [0, screen_h])

                x_buffer.append(x)
                y_buffer.append(y)

                smooth_x = np.mean(x_buffer)
                smooth_y = np.mean(y_buffer)

                cursor_x = smooth_x * MOVE_SPEED
                cursor_y = smooth_y * MOVE_SPEED

                pyautogui.moveTo(cursor_x, cursor_y)
                gesture = "MOVE"

                # ================= DISTANCE =================
                pinch_dist = get_distance(index_tip, thumb_tip)
                right_pinch_dist = get_distance(middle_tip, thumb_tip)
                scroll_dist = get_distance(index_tip, middle_tip)

                # ================= LEFT CLICK =================
                if pinch_dist < CLICK_DISTANCE:
                    if not left_clicked:
                        pyautogui.click()
                        left_clicked = True
                        gesture = "LEFT_CLICK"
                else:
                    left_clicked = False

                # ================= RIGHT CLICK =================
                if right_pinch_dist < RIGHT_CLICK_DISTANCE:
                    if not right_clicked:
                        pyautogui.rightClick()
                        right_clicked = True
                        gesture = "RIGHT_CLICK"
                else:
                    right_clicked = False

                # ================= SCROLL =================
                if scroll_dist < SCROLL_DISTANCE:
                    if lm[12].y < lm[10].y:
                        pyautogui.scroll(40)
                        gesture = "SCROLL_UP"
                    elif lm[12].y > lm[10].y:
                        pyautogui.scroll(-40)
                        gesture = "SCROLL_DOWN"

                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                cv2.circle(frame, index_tip, 8, (0,255,0), -1)
                cv2.circle(frame, thumb_tip, 8, (255,0,0), -1)
                cv2.circle(frame, middle_tip, 8, (0,0,255), -1)

        # ================= FPS & LATENCY =================
        current_time = time.time()
        fps = 1 / (current_time - prev_time)
        prev_time = current_time

        latency_ms = (current_time - frame_start_time) * 1000

        # ================= LOGGING =================
        with open(LOG_FILE, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                round(current_time, 4),
                round(fps, 2),
                round(latency_ms, 2),
                round(brightness, 2),
                hand_detected,
                gesture,
                round(pinch_dist, 2),
                round(right_pinch_dist, 2),
                round(scroll_dist, 2),
                int(cursor_x),
                int(cursor_y)
            ])

        # ================= DISPLAY =================
        cv2.putText(frame, f"FPS: {int(fps)}", (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.putText(frame, f"Brightness: {int(brightness)}", (20,70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.putText(frame, f"Gesture: {gesture}", (20,100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        cv2.imshow("Gesture System (Experimental Mode)", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
