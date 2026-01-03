import cv2
from emotions import detect_emotion

cap = cv2.VideoCapture(0)

cv2.namedWindow("Emotion Project", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Emotion Project", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)


while True:
    success, frame = cap.read()
    frame = cv2.flip(frame, 1)

    emotion = detect_emotion(frame)

    img = cv2.imread(f"{emotion}.jpeg")
    img = cv2.resize(img, (250, 250))

    frame[20:270, 20:270] = img

    cv2.putText(frame, emotion.upper(), (300, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 2, (0,255,0), 3)

    cv2.imshow("Emotion Project", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
