import cv2
import numpy as np
import mss

with mss.mss() as sct:
    monitor = sct.monitors[1]  # full screen

    while True:
        img = np.array(sct.grab(monitor))
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        cv2.imshow("Screen", img)

        if cv2.waitKey(1) == 27:  # ESC to quit
            break

cv2.destroyAllWindows()