import cv2
import argparse
import numpy as np
from datetime import datetime
from video_controller import VideoSession
          
def save_movement_history(history, key, coords):
    entry = {
        "coords": coords,
        "timestamp": datetime.now().isoformat()
    }
    if key in history:
        history[key].append(entry)
    else:
        history[key] = [entry]
        
def draw_movement_line(frame, history, key, color=(0, 0, 255), thickness=4):
    if key in  history:
        np_points = np.array([entry['coords'] for entry in movement_history[key][-10:]], dtype=np.int32)
        np_points = np_points.reshape((-1, 1, 2))
        cv2.polylines(frame, [np_points], color=color, thickness=thickness, isClosed=False)

parser = argparse.ArgumentParser()
parser.add_argument("--debug", action="store_true", help="Activate debug mode for show on screen ROI boxes.")
parser.add_argument("--record", action="store_true", help="Record video session.")
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
args = parser.parse_args()
movement_history = {}

def draw_pupils_points(frame, coords):
    fx, fy = coords
    cv2.line(frame, coords, (fx + 2, fy), (0, 255, 0), 2)
    cv2.line(frame, coords, (fx, fy + 2), (0, 255, 0), 2)

def get_reduced_roi(frame_roi, area_coords, percentage_reduction, shift = (0, 0)):
    x, y, w, h = area_coords
    (shift_x, shift_y) = shift
    if isinstance(percentage_reduction, (int, float)):
        percentage_w = percentage_h = percentage_reduction
    else:
        percentage_w, percentage_h = percentage_reduction

    reduce_w = int(w * percentage_w)
    reduce_h = int(h * percentage_h)
    offset_x, offset_y = map(lambda x: x // 2, (reduce_w, reduce_h))

    (rx, ry, rw, rh) = (x + offset_x + shift_x, y + offset_y + shift_y, w - reduce_w, h - reduce_h)

    return frame_roi[ry:ry + rh, rx:rx + rw], (offset_x + shift_x, offset_y + shift_y)
    
def detect_pupils_contours(frame):
    # Reduce color noise from frame making black & white
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(frame_gray, 1.3, 5)
 
    for (x, y, w, h) in faces:
        
        # Reduce ROI to prevent noise part of the face
        roi_gray, (face_offset_x, face_offset_y) = get_reduced_roi(frame_gray, (x, y, w, h), (0.3, 0.8), (0, -20))

        if args.debug:
            face_rx, face_ry = x + face_offset_x, y + face_offset_y
            face_rh, face_rw = roi_gray.shape
            cv2.rectangle(frame, (face_rx, face_ry), (face_rx + face_rw, face_ry + face_rh), (127, 0, 255), 2)

        # Get two big detected areas from haars classification (area = eye.x * eye.width)
        eyes = sorted(eye_cascade.detectMultiScale(roi_gray), key=lambda eye: eye[0] * eye[3], reverse=True)[:2]
        
        # Prevent only one detected eye bug (Sorry, Leela)
        if len(eyes) != 2:
            continue

        # Sort eyes detection from left to right with eye.x position
        eyes = sorted(eyes, key=lambda eye: eye[0])

        for i, (ex, ey, ew, eh) in enumerate(eyes):
            eye_key = f"eye_{i}"
            eye_gray, (eye_offset_x, eye_offset_y) = get_reduced_roi(roi_gray, (ex, ey, ew, eh), 0.23)
            
            if args.debug:
                eye_rx = x + face_offset_x + ex + eye_offset_x
                eye_ry = y + face_offset_y + ey + eye_offset_y
                eye_rh, eye_rw = eye_gray.shape
                cv2.rectangle(frame, (eye_rx, eye_ry), (eye_rx + eye_rw, eye_ry + eye_rh), (0, 255, 255), 1)

            eye_blurred = cv2.GaussianBlur(eye_gray, (5, 5), 0)
            thresh = cv2.adaptiveThreshold(eye_blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
 
            contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            contours = sorted(contours, key=lambda c: cv2.contourArea(c), reverse=True)
 
            if contours:
                (cx, cy), radius = cv2.minEnclosingCircle(contours[0])
                cx, cy, radius = int(cx), int(cy), int(radius)
 
                fx = x + face_offset_x + ex + eye_offset_x + cx
                fy = y + face_offset_y + ey + eye_offset_y + cy
                draw_pupils_points(frame, (fx, fy))
                vs.execute_on_fps_slice(save_movement_history, movement_history, eye_key, (fx, fy))

    draw_movement_line(frame, movement_history, 'eye_0', color=(255, 0, 0))
    draw_movement_line(frame, movement_history, 'eye_1', color=(0, 0, 255))

    return frame

vs = VideoSession(0).start(record=args.record)
vs.execute_loop_processing_pipeline([
    detect_pupils_contours
])
 