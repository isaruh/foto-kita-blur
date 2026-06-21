import cv2 as cv
import mediapipe as mp

mp_hands = mp.solutions.hands
hand = mp_hands.Hands()
mp_drawing = mp.solutions.drawing_utils
cap = cv.VideoCapture(0)

def open_camera():

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        flipped = cv.flip(frame, 1)
        frame_rgb = cv.cvtColor(flipped, cv.COLOR_BGR2RGB)
        final_image = flipped

        result = hand.process(frame_rgb)
        if result.multi_hand_landmarks and result.multi_handedness:
            for hand_landmarks, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
                hand_label = handedness.classification[0].label
                # print(hand_landmarks)
                finger_status = []

                # thumb
                if hand_label == "Right":
                    if hand_landmarks.landmark[2].x < hand_landmarks.landmark[17].x:
                        if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x: finger_status.append(1)
                        else: finger_status.append(0)
                    elif hand_landmarks.landmark[2].x > hand_landmarks.landmark[17].x:
                        if hand_landmarks.landmark[4].x > hand_landmarks.landmark[3].x: finger_status.append(1)
                        else: finger_status.append(0)
                else:
                    if hand_landmarks.landmark[2].x > hand_landmarks.landmark[17].x:
                        if hand_landmarks.landmark[4].x > hand_landmarks.landmark[3].x: finger_status.append(1)
                        else: finger_status.append(0)
                    elif hand_landmarks.landmark[2].x < hand_landmarks.landmark[17].x:
                        if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x: finger_status.append(1)
                        else: finger_status.append(0)

                fingertips = [8, 12, 16, 20]
                base_of_fingers = [6, 10, 14, 18]

                for i in range(4):
                    if hand_landmarks.landmark[fingertips[i]].y < hand_landmarks.landmark[base_of_fingers[i]].y:
                        finger_status.append(1)
                    else:
                        finger_status.append(0)

                if finger_status == [0, 1, 1, 0, 0]:
                    final_image = cv.blur(flipped, (20, 20))

        cv.imshow("Foto Kita Blur", final_image)

        if cv.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv.destroyAllWindows()