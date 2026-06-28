import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("model.keras")

classes = ["cat","dog","wild"]

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    img = cv2.resize(frame,(224,224))
    img = img.astype("float32")/255.0
    img = np.expand_dims(img,axis=0)

    prediction = model.predict(img, verbose=0)[0]

    index = np.argmax(prediction)

    confidence = prediction[index]*100

    label = classes[index]

    cv2.putText(
        frame,
        f"{label} ({confidence:.2f}%)",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.imshow("Animal Face Classifier",frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()

cv2.destroyAllWindows()