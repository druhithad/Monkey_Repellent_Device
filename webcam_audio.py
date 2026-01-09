from ultralytics import YOLO
import cv2
from PIL import Image
from playsound import playsound
import threading

# Load your trained YOLO model
model = YOLO(r"C:\Users\D LAHARI\Desktop\DKVP\IOT Projects\monkey repeller\best (2).pt")

# Initialize webcam
cap = cv2.VideoCapture(0)

# Path to the distress call audio file
audio_path = r"C:\Users\D LAHARI\Desktop\DKVP\IOT Projects\monkey repeller\distress_audio.mpeg"

# Flag to indicate if audio is currently playing
is_playing = False

def play_audio():
    global is_playing
    is_playing = True
    playsound(audio_path)
    is_playing = False

while True:
    # Capture frame-by-frame from the webcam
    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame")
        break

    # Perform prediction on the current frame
    results = model(frame, verbose=False)

    # Extract the class names detected in the frame
    detected_classes = [model.names[int(cls)] for cls in results[0].boxes.cls]

    # Check if "Monkey" is detected
    if "Monkey" in detected_classes:
        print("Monkey detected!")
        
        # Play audio if it's not already playing
        if not is_playing:
            audio_thread = threading.Thread(target=play_audio)
            audio_thread.start()

        # Visualize the predictions on the frame
        annotated_frame = results[0].plot()

        # Convert from BGR (OpenCV format) to RGB (PIL format) to save the image
        annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        output_image = Image.fromarray(annotated_frame_rgb)

        # Save the output image with detections
        output_image.save('monkey_detected_output.png')

        # Display the frame with detection
        cv2.imshow('Monkey Detection', annotated_frame)

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close windows
cap.release()
cv2.destroyAllWindows()
