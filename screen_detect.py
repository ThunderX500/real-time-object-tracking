import pathlib
temp = pathlib.PosixPath
pathlib.PosixPath = pathlib.WindowsPath

import time
import threading
import tkinter as tk
import cv2
import numpy as np
import serial
import torch
import win32api
import win32gui
import win32con
from mss import mss

# ===== PATHS =====
YOLO_PATH = "yolov5-master/yolov5-master"
MODEL_PATH = "best.pt"

# ===== SERIAL =====
arduino = serial.Serial("COM3", 115200, timeout=0.1)
time.sleep(2)

# ===== LOAD MODEL =====
model = torch.hub.load(
    YOLO_PATH,
    "custom",
    path=MODEL_PATH,
    source="local",
    force_reload=True
)

model.iou = 0.45
model.max_det = 10

# ===== SCREEN CAPTURE =====
sct = mss()
full_monitor = sct.monitors[1]
screen_w = full_monitor["width"]
screen_h = full_monitor["height"]

# ===== WINDOWS =====
MAIN_WINDOW = "YOLO Circle Tracking Demo"
CONTROL_WINDOW = "Controls"

cv2.namedWindow(MAIN_WINDOW, cv2.WINDOW_NORMAL)
cv2.namedWindow(CONTROL_WINDOW, cv2.WINDOW_NORMAL)
cv2.resizeWindow(MAIN_WINDOW, 800, 800)
cv2.resizeWindow(CONTROL_WINDOW, 500, 320)

def nothing(x):
    pass

# ===== TRACKBARS =====
cv2.createTrackbar("conf x100", CONTROL_WINDOW, 40, 100, nothing)
cv2.createTrackbar("x_div", CONTROL_WINDOW, 5, 20, nothing)
cv2.createTrackbar("y_div", CONTROL_WINDOW, 5, 20, nothing)
cv2.createTrackbar("deadzone", CONTROL_WINDOW, 10, 100, nothing)
cv2.createTrackbar("fov_size", CONTROL_WINDOW, 640, min(screen_w, screen_h), nothing)

# ===== OVERLAY STATE =====
overlay_left = 0
overlay_top = 0
overlay_size = 640
overlay_running = True

# ===== REAL SCREEN OVERLAY =====
def overlay_loop():
    global overlay_left, overlay_top, overlay_size, overlay_running

    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)

    transparent_color = "magenta"
    root.config(bg=transparent_color)
    root.wm_attributes("-transparentcolor", transparent_color)

    canvas = tk.Canvas(
        root,
        bg=transparent_color,
        highlightthickness=0,
        bd=0
    )
    canvas.pack(fill="both", expand=True)

    root.update_idletasks()
    hwnd = root.winfo_id()

    ex_style = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
    ex_style |= (
        win32con.WS_EX_LAYERED |
        win32con.WS_EX_TRANSPARENT |
        win32con.WS_EX_TOPMOST |
        win32con.WS_EX_TOOLWINDOW
    )
    win32gui.SetWindowLong(hwnd, win32con.GWL_EXSTYLE, ex_style)

    def refresh():
        if not overlay_running:
            root.destroy()
            return

        size = max(50, overlay_size)
        x = overlay_left
        y = overlay_top

        root.geometry(f"{size}x{size}+{x}+{y}")
        canvas.config(width=size, height=size)
        canvas.delete("all")

        # border only
        canvas.create_rectangle(
            2, 2, size - 2, size - 2,
            outline="yellow",
            width=3
        )

        # center cross only
        cx = size // 2
        cy = size // 2
        canvas.create_line(cx - 10, cy, cx + 10, cy, fill="red", width=2)
        canvas.create_line(cx, cy - 10, cx, cy + 10, fill="red", width=2)

        root.after(16, refresh)

    refresh()
    root.mainloop()

threading.Thread(target=overlay_loop, daemon=True).start()

# ===== HELPERS =====
def send_coordinates(code: str):
    arduino.write(code.encode())

def build_move_code(dx: int, dy: int, x_div: int, y_div: int, deadzone: int):
    if abs(dx) < deadzone and abs(dy) < deadzone:
        return None

    x_div = max(1, x_div)
    y_div = max(1, y_div)

    sx = int(dx / x_div)
    sy = int(dy / y_div)

    # force tiny minimum movement if still outside deadzone
    if sx == 0 and abs(dx) >= deadzone:
        sx = 1 if dx > 0 else -1
    if sy == 0 and abs(dy) >= deadzone:
        sy = 1 if dy > 0 else -1

    x_dir = "p" if sx >= 0 else "n"
    y_dir = "p" if sy >= 0 else "n"

    x_val = abs(sx)
    y_val = abs(sy)

    return f"{x_dir},{x_val},{y_dir},{y_val}*"

# ===== FPS =====
prev_time = 0.0
fps = 0.0

while True:
    conf = cv2.getTrackbarPos("conf x100", CONTROL_WINDOW) / 100.0
    x_div = cv2.getTrackbarPos("x_div", CONTROL_WINDOW)
    y_div = cv2.getTrackbarPos("y_div", CONTROL_WINDOW)
    deadzone = cv2.getTrackbarPos("deadzone", CONTROL_WINDOW)
    fov_size = max(50, cv2.getTrackbarPos("fov_size", CONTROL_WINDOW))

    # ALWAYS CENTERED
    left = (screen_w - fov_size) // 2
    top = (screen_h - fov_size) // 2

    overlay_left = left
    overlay_top = top
    overlay_size = fov_size

    model.conf = conf

    monitor = {
        "top": top,
        "left": left,
        "width": fov_size,
        "height": fov_size
    }

    screenshot = np.array(sct.grab(monitor))
    frame = cv2.cvtColor(screenshot, cv2.COLOR_BGRA2BGR)

    # keep internal inference size stable
    results = model(frame, size=640)
    df = results.pandas().xyxy[0]

    screen_center = (fov_size // 2, fov_size // 2)
    cv2.circle(frame, screen_center, 4, (0, 0, 255), -1)

    try:
        best_distance = float("inf")
        best_target = None
        best_box = None
        best_conf = None

        for i in range(len(df)):
            xmin = int(df.iloc[i, 0])
            ymin = int(df.iloc[i, 1])
            xmax = int(df.iloc[i, 2])
            ymax = int(df.iloc[i, 3])
            det_conf = float(df.iloc[i, 4])

            cx = int(xmin + (xmax - xmin) / 2)
            cy = int(ymin + (ymax - ymin) / 2)

            dist = ((cx - screen_center[0]) ** 2 + (cy - screen_center[1]) ** 2) ** 0.5

            if dist < best_distance:
                best_distance = dist
                best_target = (cx, cy)
                best_box = (xmin, ymin, xmax, ymax)
                best_conf = det_conf

        if best_target is not None:
            xmin, ymin, xmax, ymax = best_box
            cx, cy = best_target

            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
            cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)
            cv2.line(frame, screen_center, best_target, (255, 255, 0), 1)

            cv2.putText(
                frame,
                f"{best_conf:.2f}",
                (xmin, max(ymin - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

            dx = cx - screen_center[0]
            dy = cy - screen_center[1]

            # normalize movement to 640 baseline
            scale_factor = fov_size / 640.0
            dx = int(dx * scale_factor)
            dy = int(dy * scale_factor)

            # hold RIGHT CLICK to send movement
            if win32api.GetAsyncKeyState(0x02):
                code = build_move_code(dx, dy, x_div, y_div, deadzone)
                if code is not None:
                    send_coordinates(code)

    except Exception:
        pass

    # ===== FPS =====
    current_time = time.time()
    new_fps = 1 / (current_time - prev_time) if prev_time != 0 else 0
    prev_time = current_time
    fps = 0.9 * fps + 0.1 * new_fps

    cv2.putText(
        frame,
        f"FPS: {int(fps)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"conf={conf:.2f} x_div={x_div} y_div={y_div} deadzone={deadzone}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"centered fov={fov_size}",
        (10, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow(MAIN_WINDOW, frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

overlay_running = False
arduino.close()
cv2.destroyAllWindows()