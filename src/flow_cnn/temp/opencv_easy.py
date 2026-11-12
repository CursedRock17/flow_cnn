import numpy as np
import cv2

# Open a Capture on Device 0
device = 0
cap = cv2.VideoCapture(device)

# Constant Running Process
while True:
    # Read Frames
    ret, frame = cap.read()

    # If frame not correct
    if not ret:
        break

    # Display the frame
    cv2.imshow('Arducam: ', frame)

    # Break the loop on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Done
cap.release()
cv2.destroyAllWindows()
