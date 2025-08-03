import cv2
import numpy as np

# Initialize Video Capture
cap = cv2.VideoCapture(0)  # 0 for webcam, or replace with "video.mp4" for CCTV footage
fgbg = cv2.createBackgroundSubtractorMOG2()  # Background subtractor

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to grayscale and apply background subtraction
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    fgmask = fgbg.apply(gray)

    # Find contours of moving objects
    contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        if cv2.contourArea(contour) > 500:  # Ignore small movements
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(frame, "Intruder Detected!", (x, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    # Display the processed frame
    cv2.imshow("Intruder Detection", frame)

    # Press 'q' to exit
    if cv2.waitKey(20) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


