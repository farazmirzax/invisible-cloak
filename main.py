import cv2
import numpy as np
import time

def main():
    cap = cv2.VideoCapture(0)
    print("Warming up camera... Step out of the frame!")
    time.sleep(3)
    background = None

    # 1. Capture the clean background
    for i in range(60):
        ret, frame = cap.read()
        if ret:
            background = frame
    
    if background is None:
        print("Error: Could not read from the webcam.")
        return

    background = cv2.flip(background, 1)
    print("Background locked in! Step in with your black t-shirt.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        # 2. Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # 3. Define the mathematical range for BLACK in HSV.
        # Hue doesn't matter (0-180). Saturation doesn't matter (0-255).
        # Value (Brightness) is the key: we look for anything very dark (0 to 50).
        # You might need to tweak '50' up or down depending on your room's lighting!
        lower_black = np.array([0, 0, 0])
        upper_black = np.array([180, 100, 90])
        
        # Create the mask for black pixels
        mask1 = cv2.inRange(hsv, lower_black, upper_black)

        # 4. Refine the mask (Morphological Operations)
        mask1 = cv2.morphologyEx(mask1, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask1 = cv2.morphologyEx(mask1, cv2.MORPH_DILATE, np.ones((3, 3), np.uint8))

        # 5. Create an inverted mask
        mask2 = cv2.bitwise_not(mask1)

        # 6. The Substitution
        # Grab the background pixels where the mask is white (the black shirt/shadows)
        res1 = cv2.bitwise_and(background, background, mask=mask1)
        
        # Grab the current frame pixels where the mask is black (the rest of the room)
        res2 = cv2.bitwise_and(frame, frame, mask=mask2)

        # Add them together
        final_output = cv2.add(res1, res2)

        # Show the glitchy magic
        cv2.imshow("Invisibility Cloak", final_output)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()