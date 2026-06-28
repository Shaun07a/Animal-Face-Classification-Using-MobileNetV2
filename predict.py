import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("model.keras")

classes = ["cat","dog","wild"]

image_path = input("Enter image path: ")

img = cv2.imread(image_path)

if img is None:
    print("Image not found!")
    exit()

display = img.copy()

img = cv2.resize(img,(224,224))
img = img.astype("float32")/255.0
img = np.expand_dims(img,axis=0)

prediction = model.predict(img)[0]

index = np.argmax(prediction)

confidence = prediction[index]*100

label = classes[index]

cv2.putText(
    display,
    f"{label} ({confidence:.2f}%)",
    (20,40),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0,255,0),
    2
)

cv2.imshow("Prediction",display)

print("Prediction :",label)
print("Confidence :",confidence)

cv2.waitKey(0)
cv2.destroyAllWindows()