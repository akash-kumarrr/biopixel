import numpy as np
import cv2 as cv

cap = cv.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

while True:
    ret, frame = cap.read()
    frame = cv.resize(frame, (224, 224))
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break
    
    rgb_img = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    normalized_frame = rgb_img.astype(np.float32)/255.0
    
    cv.imshow('frame', rgb_img)
    print(len(normalized_frame))
    if cv.waitKey(1) == ord('q'):
        break

cap.release()
cv.destroyAllWindows()