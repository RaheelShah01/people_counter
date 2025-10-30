from ultralytics import YOLO
import cv2
from sort import *

# --------------------------
# Setup
# --------------------------
cap = cv2.VideoCapture("people.mp4")
model = YOLO("yolo11n.pt")

mask = cv2.imread("mask.png", cv2.IMREAD_GRAYSCALE)
graphics_top = cv2.imread("graphics.png", cv2.IMREAD_UNCHANGED)

tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)
classNames = model.names

limitsUp = [103, 161, 296, 161]
limitsDown = [527, 489, 735, 489]
totalCountUp, totalCountDown = [], []


def overlayPNG(imgBack, imgFront, pos=[0, 0]):
    hf, wf, cf = imgFront.shape
    hb, wb, cb = imgBack.shape

    x1, y1 = max(pos[0], 0), max(pos[1], 0)
    x2, y2 = min(pos[0] + wf, wb), min(pos[1] + hf, hb)

    # For negative positions, change the starting position in the overlay image
    x1_overlay = 0 if pos[0] >= 0 else -pos[0]
    y1_overlay = 0 if pos[1] >= 0 else -pos[1]

    # Calculate the dimensions of the slice to overlay
    wf, hf = x2 - x1, y2 - y1

    # If overlay is completely outside background, return original background
    if wf <= 0 or hf <= 0:
        return imgBack

    # Extract the alpha channel from the foreground and create the inverse mask
    alpha = imgFront[y1_overlay:y1_overlay + hf, x1_overlay:x1_overlay + wf, 3] / 255.0
    inv_alpha = 1.0 - alpha

    # Extract the RGB channels from the foreground
    imgRGB = imgFront[y1_overlay:y1_overlay + hf, x1_overlay:x1_overlay + wf, 0:3]

    # Alpha blend the foreground and background
    for c in range(0, 3):
        imgBack[y1:y2, x1:x2, c] = imgBack[y1:y2, x1:x2, c] * inv_alpha + imgRGB[:, :, c] * alpha

    return imgBack


def draw_fancy_box(img, bbox, color=(255, 0, 255), thick=2, radius=10, l=25):
    x, y, w, h = bbox
    x2, y2 = x + w, y + h
    cv2.rectangle(img, (x, y), (x2, y2), color, thick)
    # Corner lines
    cv2.line(img, (x, y), (x + l, y), color, thick)
    cv2.line(img, (x, y), (x, y + l), color, thick)
    cv2.line(img, (x2, y), (x2 - l, y), color, thick)
    cv2.line(img, (x2, y), (x2, y + l), color, thick)
    cv2.line(img, (x, y2), (x + l, y2), color, thick)
    cv2.line(img, (x, y2), (x, y2 - l), color, thick)
    cv2.line(img, (x2, y2), (x2 - l, y2), color, thick)
    cv2.line(img, (x2, y2), (x2, y2 - l), color, thick)


def draw_text_shadow(img, text, pos, scale=1, color=(255, 255, 255), shadow=(0, 0, 0), thickness=2):
    x, y = pos
    cv2.putText(img, text, (x + 2, y + 2), cv2.FONT_HERSHEY_SIMPLEX, scale, shadow, thickness + 1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Region mask + overlay graphics
    imgRegion = cv2.bitwise_and(frame, frame, mask=mask)
    img = overlayPNG(frame, graphics_top, (730, 0))

    # YOLO detection
    results = model(imgRegion, stream=True)
    detections = np.empty((0, 5))

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            if classNames[cls] != "person":
                continue
            conf = float(box.conf[0])
            if conf < 0.3:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detections = np.vstack((detections, np.array([x1, y1, x2, y2, conf])))

    # Tracking
    tracked = tracker.update(detections)

    # Counting Lines
    cv2.line(img, (limitsUp[0], limitsUp[1]), (limitsUp[2], limitsUp[3]), (0, 0, 255), 4)
    cv2.line(img, (limitsDown[0], limitsDown[1]), (limitsDown[2], limitsDown[3]), (0, 0, 255), 4)

    # Track visualization
    for x1, y1, x2, y2, track_id in tracked:
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        w, h = x2 - x1, y2 - y1
        cx, cy = x1 + w // 2, y1 + h // 2

        # Fancy bbox
        draw_fancy_box(img, (x1, y1, w, h), color=(255, 0, 180), thick=3, l=20)

        # ID text
        draw_text_shadow(img, f'ID {int(track_id)}', (x1, y1 - 10), scale=0.8, color=(255, 255, 255))

        # Center point
        cv2.circle(img, (cx, cy), 5, (255, 0, 180), cv2.FILLED)

        # Count logic
        if limitsUp[0] < cx < limitsUp[2] and abs(cy - limitsUp[1]) < 15 and track_id not in totalCountUp:
            totalCountUp.append(track_id)
            cv2.line(img, (limitsUp[0], limitsUp[1]), (limitsUp[2], limitsUp[3]), (0, 255, 0), 5)

        if limitsDown[0] < cx < limitsDown[2] and abs(cy - limitsDown[1]) < 15 and track_id not in totalCountDown:
            totalCountDown.append(track_id)
            cv2.line(img, (limitsDown[0], limitsDown[1]), (limitsDown[2], limitsDown[3]), (0, 255, 0), 5)

    # Display counters with smooth top bar
    draw_text_shadow(img, f'{len(totalCountUp)}', (950, 80), scale=2, color=(80, 255, 80))
    draw_text_shadow(img, f'{len(totalCountDown)}', (1200, 80), scale=2, color=(80, 150, 255))

    cv2.imshow("Footfall Counter", img)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
