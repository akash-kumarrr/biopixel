import cv2

# Initialize the webcam. Use 0 for built-in, 1 or higher for external USB cameras.
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()
    
    # If the frame was not grabbed successfully, break the loop
    if not ret:
        print("Error: Can't receive frame. Exiting...")
        break

    # Display the resulting frame in a window named 'Webcam Stream'
    cv2.imshow('Webcam Stream', frame)

    # Stop the stream when the 'q' key is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the hardware capture and close all windows
cap.release()
cv2.destroyAllWindows()
