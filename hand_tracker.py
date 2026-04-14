"""Live hand tracking with webcam.

This script opens the camera, detects hands locally, and draws landmarks
on top of the video feed. Press ESC or q to exit.
"""

from __future__ import annotations

from collections.abc import Iterable
from math import hypot

import cv2

try:
    import mediapipe as mp
except ImportError as exc:  # pragma: no cover - runtime dependency guard
    raise SystemExit(
        "Missing dependency: mediapipe. Install requirements before running this script."
    ) from exc


def _distance(point_a, point_b) -> float:
    return hypot(point_a.x - point_b.x, point_a.y - point_b.y)


def _finger_extended(hand_landmarks, tip_index, pip_index) -> bool:
    tip = hand_landmarks.landmark[tip_index]
    pip = hand_landmarks.landmark[pip_index]
    return tip.y < pip.y


def _thumb_extended(hand_landmarks) -> bool:
    landmarks = hand_landmarks.landmark
    wrist = landmarks[mp.solutions.hands.HandLandmark.WRIST]
    thumb_tip = landmarks[mp.solutions.hands.HandLandmark.THUMB_TIP]
    thumb_ip = landmarks[mp.solutions.hands.HandLandmark.THUMB_IP]
    index_mcp = landmarks[mp.solutions.hands.HandLandmark.INDEX_FINGER_MCP]
    return _distance(thumb_tip, wrist) > _distance(thumb_ip, wrist) and _distance(
        thumb_tip, index_mcp
    ) > _distance(thumb_ip, index_mcp)


def _is_open_palm(hand_landmarks) -> bool:
    return all(
        (
            _thumb_extended(hand_landmarks),
            _finger_extended(
                hand_landmarks,
                mp.solutions.hands.HandLandmark.INDEX_FINGER_TIP,
                mp.solutions.hands.HandLandmark.INDEX_FINGER_PIP,
            ),
            _finger_extended(
                hand_landmarks,
                mp.solutions.hands.HandLandmark.MIDDLE_FINGER_TIP,
                mp.solutions.hands.HandLandmark.MIDDLE_FINGER_PIP,
            ),
            _finger_extended(
                hand_landmarks,
                mp.solutions.hands.HandLandmark.RING_FINGER_TIP,
                mp.solutions.hands.HandLandmark.RING_FINGER_PIP,
            ),
            _finger_extended(
                hand_landmarks,
                mp.solutions.hands.HandLandmark.PINKY_TIP,
                mp.solutions.hands.HandLandmark.PINKY_PIP,
            ),
        )
    )


def _hand_key(hand_index: int, handedness) -> str:
    if handedness and handedness.classification:
        label = handedness.classification[0].label
        score = handedness.classification[0].score
        return f"{label} ({score:.2f})"
    return f"Hand {hand_index + 1}"


def main() -> int:
    capture = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not capture.isOpened():
        print("Could not open the webcam.")
        return 1

    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    drawer = mp.solutions.drawing_utils
    styles = mp.solutions.drawing_styles
    previous_wrist_positions: dict[str, float] = {}

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("Failed to read frame from webcam.")
                return 1

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame.flags.writeable = False
            result = hands.process(rgb_frame)
            rgb_frame.flags.writeable = True

            tracked_states: list[str] = []
            if result.multi_hand_landmarks:
                handedness_list: Iterable | None = result.multi_handedness

                for hand_index, hand_landmarks in enumerate(result.multi_hand_landmarks):
                    handedness = None
                    if handedness_list and hand_index < len(handedness_list):
                        handedness = handedness_list[hand_index]

                    wrist = hand_landmarks.landmark[
                        mp.solutions.hands.HandLandmark.WRIST
                    ]
                    hand_name = _hand_key(hand_index, handedness)
                    previous_wrist_y = previous_wrist_positions.get(hand_name)
                    current_wrist_y = wrist.y
                    previous_wrist_positions[hand_name] = current_wrist_y

                    if previous_wrist_y is None:
                        motion = "parada"
                    else:
                        delta = current_wrist_y - previous_wrist_y
                        if delta < -0.015:
                            motion = "subindo"
                        elif delta > 0.015:
                            motion = "descendo"
                        else:
                            motion = "parada"

                    open_palm = _is_open_palm(hand_landmarks)
                    state_text = f"{hand_name}: palma {'aberta' if open_palm else 'fechada'} | {motion}"
                    tracked_states.append(state_text)

                    drawer.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp.solutions.hands.HAND_CONNECTIONS,
                        styles.get_default_hand_landmarks_style(),
                        styles.get_default_hand_connections_style(),
                    )

            if not result.multi_hand_landmarks:
                previous_wrist_positions.clear()

            cv2.putText(
                frame,
                "ESC/q to exit",
                (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (220, 220, 220),
                2,
                cv2.LINE_AA,
            )

            y_position = 64
            for state in tracked_states[:3]:
                cv2.putText(
                    frame,
                    state,
                    (12, y_position),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (80, 220, 120),
                    2,
                    cv2.LINE_AA,
                )
                y_position += 28

            cv2.imshow("Hand Tracker", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        hands.close()
        capture.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())