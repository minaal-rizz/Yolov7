'''import cv2
import torch
from pathlib import Path
from models.experimental import attempt_load
from utils.general import non_max_suppression, scale_coords
from utils.datasets import letterbox
import numpy as np

# Load YOLOv7 model
device = torch.device("cpu")
model = attempt_load("yolov7.pt", map_location=device)
model.eval()

names = model.module.names if hasattr(model, 'module') else model.names

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = letterbox(frame, new_shape=640)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1)
    img = np.ascontiguousarray(img)
    img = torch.from_numpy(img).float().to(device)
    img /= 255.0
    if img.ndimension() == 3:
        img = img.unsqueeze(0)

    with torch.no_grad():
        pred = model(img)[0]
        pred = non_max_suppression(pred, 0.25, 0.45, classes=None, agnostic=False)

    for det in pred:
        if det is not None and len(det):
            det[:, :4] = scale_coords(img.shape[2:], det[:, :4], frame.shape).round()
            for xyxy, conf, cls in det:
                label = f'{names[int(cls)]} {conf:.2f}'
                cv2.rectangle(frame, (int(xyxy[0]), int(xyxy[1])),
                              (int(xyxy[2]), int(xyxy[3])), (0, 255, 0), 2)
                cv2.putText(frame, label, (int(xyxy[0]), int(xyxy[1]) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.imshow("YOLOv7 Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
'''

import cv2
import torch
import numpy as np
from pathlib import Path

# Import YOLOv7 utils
from models.experimental import attempt_load  # for loading the model
from utils.general import non_max_suppression, scale_coords  # for post-processing
from utils.datasets import letterbox  # for resizing while keeping aspect ratio

# =====================
# Step 1: Load the YOLOv7 model
# =====================
device = torch.device("cpu")  # Use CPU (change to 'cuda' if using GPU)
model = attempt_load("yolov7.pt", map_location=device)  # Load trained model weights
model.eval()  # Set model to evaluation mode

# Get class names from the model
names = model.module.names if hasattr(model, 'module') else model.names

# =====================
# Step 2: Start webcam feed
# =====================
cap = cv2.VideoCapture(0)  # 0 = default camera

while True:
    ret, frame = cap.read()
    if not ret:
        break  # Exit if frame not received

    # =====================
    # Step 3: Preprocess the frame for YOLOv7
    # =====================
    img = letterbox(frame, new_shape=640)[0]  # Resize image with aspect ratio preserved
    img = img[:, :, ::-1].transpose(2, 0, 1)  # Convert BGR to RGB and rearrange shape (HWC → CHW)
    img = np.ascontiguousarray(img)  # Ensure array is in correct memory layout

    img_tensor = torch.from_numpy(img).float().to(device)  # Convert to torch tensor
    img_tensor /= 255.0  # Normalize to [0, 1]
    if img_tensor.ndimension() == 3:
        img_tensor = img_tensor.unsqueeze(0)  # Add batch dimension if needed

    # =====================
    # Step 4: Inference
    # =====================
    with torch.no_grad():
        pred = model(img_tensor)[0]  # Forward pass
        pred = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.45)  # Apply NMS

    # =====================
    # Step 5: Draw detections
    # =====================
    for det in pred:
        if det is not None and len(det):
            # Rescale boxes to match original frame
            det[:, :4] = scale_coords(img_tensor.shape[2:], det[:, :4], frame.shape).round()

            for *xyxy, conf, cls in det:
                label = f'{names[int(cls)]} {conf:.2f}'  # Class name and confidence
                # Draw bounding box
                cv2.rectangle(frame, (int(xyxy[0]), int(xyxy[1])),
                              (int(xyxy[2]), int(xyxy[3])), (0, 255, 0), 2)
                # Draw label above box
                cv2.putText(frame, label, (int(xyxy[0]), int(xyxy[1]) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # =====================
    # Step 6: Display the result
    # =====================
    cv2.imshow("YOLOv7 Detection", frame)

    # Exit when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# =====================
# Step 7: Clean up
# =====================
cap.release()
cv2.destroyAllWindows()




