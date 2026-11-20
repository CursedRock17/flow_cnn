import cv2

# Open a Capture on the ArduCam B0332 - Capture w/Video For Linux 2
device = "/dev/video0"
cap = cv2.VideoCapture(device, cv2.CAP_V4L2)

# Make sure that the device is able to open first
if not cap.isOpened():
    raise RuntimeError("Failed to open /dev/video6. Check permissions or device index.")

# Prior to doing anything, we must set our FOURCC format to Motion-JPEG
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

# Set the Camera Resolution to 640x480
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Set the buffersize to 1
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# Verify what the camera driver actually negotiated
actual_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
actual_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
actual_fps = cap.get(cv2.CAP_PROP_FPS)
print(f"Negotiated stream: {actual_w}x{actual_h} @ {actual_fps} FPS")

# For these testing runs, create a failed frames count to see how often it fails
failed_frames = 0

# Constant Running Process
while True:
    # Read Frames
    ret, frame = cap.read()

    # If frame not correct
    if not ret:
        failed_frames += 1
        print(f"Warning: dropped frame ({failed_frames}/10)")
        if failed_frames >= 10:
            print("Error: Too many dropped frames")
            break
        continue

    # Display the frame
    failed_frames = 0
    #cv2.imshow('Arducam: ', frame)

    # Break the loop on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Done
cap.release()
cv2.destroyAllWindows()
