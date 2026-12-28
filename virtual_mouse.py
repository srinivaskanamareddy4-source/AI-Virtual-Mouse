
import cv2
import mediapipe as mp
import pyautogui
import math
import time

# ---------------- CAMERA ----------------
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera not detected!")
    exit()

# ---------------- MEDIAPIPE ----------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ---------------- SCREEN ----------------
screen_width, screen_height = pyautogui.size()

smooth_x = 0
smooth_y = 0
smoothening = 7

# ---------------- GESTURE SETTINGS ----------------
left_clicking = False
right_clicking = False

scroll_cooldown = 0.25
last_scroll_time = 0

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.02

print("AI Virtual Mouse Started!")
print("Press ESC to exit.")

# ---------------- MAIN LOOP ----------------
try:
    while True:

        success, frame = camera.read()

        if not success:
            print("Camera frame not received!")
            break

        frame = cv2.flip(frame, 1)

        frame_height, frame_width, _ = frame.shape

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        status = "Show your hand"

        if results.multi_hand_landmarks:

            for hand_landmarks in results.multi_hand_landmarks:

                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                # Finger landmarks
                thumb = hand_landmarks.landmark[4]
                index = hand_landmarks.landmark[8]
                middle = hand_landmarks.landmark[12]
                ring = hand_landmarks.landmark[16]
                pinky = hand_landmarks.landmark[20]

                # ---------------- CURSOR MOVEMENT ----------------
                target_x = int(index.x * screen_width)
                target_y = int(index.y * screen_height)

                smooth_x += (target_x - smooth_x) / smoothening
                smooth_y += (target_y - smooth_y) / smoothening

                pyautogui.moveTo(
                    int(smooth_x),
                    int(smooth_y)
                )

                # ---------------- GESTURE DISTANCES ----------------
                left_distance = math.hypot(
                    index.x - thumb.x,
                    index.y - thumb.y
                )

                right_distance = math.hypot(
                    middle.x - thumb.x,
                    middle.y - thumb.y
                )

                down_distance = math.hypot(
                    ring.x - thumb.x,
                    ring.y - thumb.y
                )

                up_distance = math.hypot(
                    pinky.x - thumb.x,
                    pinky.y - thumb.y
                )

                current_time = time.time()

                # ---------------- RIGHT CLICK ----------------
                if right_distance < 0.05:

                    if not right_clicking:
                        pyautogui.rightClick()
                        right_clicking = True

                    status = "RIGHT CLICK"

                else:
                    right_clicking = False

                # ---------------- SCROLL DOWN ----------------
                if (
                    down_distance < 0.05
                    and right_distance >= 0.05
                    and current_time - last_scroll_time > scroll_cooldown
                ):

                    pyautogui.scroll(-3)
                    last_scroll_time = current_time
                    status = "SCROLL DOWN"

                # ---------------- SCROLL UP ----------------
                elif (
                    up_distance < 0.05
                    and right_distance >= 0.05
                    and current_time - last_scroll_time > scroll_cooldown
                ):

                    pyautogui.scroll(3)
                    last_scroll_time = current_time
                    status = "SCROLL UP"

                # ---------------- LEFT CLICK ----------------
                if (
                    left_distance < 0.05
                    and right_distance >= 0.05
                    and down_distance >= 0.05
                    and up_distance >= 0.05
                ):

                    if not left_clicking:
                        pyautogui.click()
                        left_clicking = True

                    status = "LEFT CLICK"

                else:
                    left_clicking = False

        else:
            left_clicking = False
            right_clicking = False

        # ---------------- DISPLAY ----------------
        cv2.putText(
            frame,
            "AI VIRTUAL MOUSE",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Status: " + status,
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "ESC = Exit",
            (10, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow("AI Virtual Mouse", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

finally:
    camera.release()
    hands.close()
    cv2.destroyAllWindows()
    print("AI Virtual Mouse Closed!")
