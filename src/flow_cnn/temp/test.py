import cv2

cap = cv2.VideoCapture("/dev/video0", cv2.CAP_V4L2)
print("Opened: ", cap.isOpened(), flush=True)

if cap.isOpened():
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Caputring frame: ", flush=True)
    ok, frame = cap.read()

    print("Frame Gotten: ", ok, flush=True)

    if ok:
        print("Shape: ", frame.shape)
        cv2.imwrite("/tmp/ov9281_test.png", frame)

cap.release()
print("Done", flush=True)

