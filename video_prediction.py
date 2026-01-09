from ultralytics import YOLO
import cv2
from PIL import Image
import pygame
import os

# =========================
# Configuration
# =========================

# Path to your trained YOLO model (removed extra quotes)
MODEL_PATH = r"C:\Users\D LAHARI\OneDrive\Desktop\DKVP\IOT Projects\monkey repeller\best (2).pt"

# Path to the video file
VIDEO_PATH = r"C:\Users\D LAHARI\OneDrive\Desktop\DKVP\IOT Projects\monkey repeller\6574996-uhd_3840_2160_25fps.mp4"

# Path to the audio alert file (must be .mp3 or .wav)
AUDIO_FILE = r"C:\Users\D LAHARI\OneDrive\Desktop\DKVP\IOT Projects\monkey repeller\distress_audio.mpeg"

# Output image name
OUTPUT_IMAGE = "monkey_detected_output.png"

# Display size
OUTPUT_WIDTH = 1000
OUTPUT_HEIGHT = 850

# =========================
# Initialization
# =========================

def main():
    try:
        # Load YOLO model
        model = YOLO(MODEL_PATH)
        if model is None:
            raise ValueError("Failed to load YOLO model")

        # Initialize video capture
        cap = cv2.VideoCapture(VIDEO_PATH)
        if not cap.isOpened():
            raise IOError("Error: Could not open video.")

        # Initialize audio system
        pygame.mixer.init()
        if not os.path.exists(AUDIO_FILE):
            raise FileNotFoundError(f"Audio file not found at {AUDIO_FILE}")

        # =========================
        # Main Loop
        # =========================
        while True:
            ret, frame = cap.read()
            if not ret:
                print("End of video or failed to grab frame.")
                break

            # Run YOLO inference
            results = model(frame, verbose=False)

            # Detect class names
            detected_classes = []
            if results[0].boxes is not None and results[0].boxes.cls.numel() > 0:
                detected_classes = [model.names[int(cls)] for cls in results[0].boxes.cls]

            # Check for 'Monkey'
            if "Monkey" in detected_classes:
                print("Monkey detected!")

                # Play audio alert if not already playing
                if not pygame.mixer.music.get_busy():
                    pygame.mixer.music.load(AUDIO_FILE)
                    pygame.mixer.music.play()

                # Annotate frame
                annotated_frame = results[0].plot()

                # Convert BGR to RGB for saving
                annotated_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                image_to_save = Image.fromarray(annotated_rgb)
                image_to_save.save(OUTPUT_IMAGE)

                # Resize and display the frame
                resized_frame = cv2.resize(annotated_frame, (OUTPUT_WIDTH, OUTPUT_HEIGHT))
                cv2.imshow("Monkey Detection", resized_frame)
            else:
                # Stop audio if no monkey is detected
                if pygame.mixer.music.get_busy():
                    pygame.mixer.music.stop()

                # Display normal frame if no detection
                if frame is not None:
                    resized_frame = cv2.resize(frame, (OUTPUT_WIDTH, OUTPUT_HEIGHT))
                    cv2.imshow("Monkey Detection", resized_frame)

            # Quit when 'q' is pressed
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except Exception as e:
        print(f"An error occurred: {str(e)}")
    finally:
        # =========================
        # Cleanup
        # =========================
        if 'cap' in locals() and cap.isOpened():
            cap.release()
        pygame.mixer.quit()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()