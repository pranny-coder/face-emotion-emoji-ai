import cv2
import numpy as np
from tensorflow.keras.models import load_model

# load model
model = load_model("emotion_model.h5")

emotions = ["angry","disgust","fear","happy","sad","surprise","neutral"]

# face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (48,48))
        face = face/255.0
        face = np.reshape(face, (1,48,48,1))

        pred = model.predict(face, verbose=0)
        emotion = emotions[np.argmax(pred)]

        # load emoji image
        emoji_img = cv2.imread(f"emojis/{emotion}.png")

        if emoji_img is not None:
            emoji_img = cv2.resize(emoji_img, (100,100))

            # position emoji top-right
            ex, ey = x+w+10, y
            eh, ew, _ = emoji_img.shape

            # ensure inside frame
            if ey+eh < frame.shape[0] and ex+ew < frame.shape[1]:
                frame[ey:ey+eh, ex:ex+ew] = emoji_img

        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
        cv2.putText(frame, emotion.upper(), (x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9,(0,255,0),2)

    cv2.imshow("AI Emoji Predictor", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
