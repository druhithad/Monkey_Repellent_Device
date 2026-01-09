from ultralytics import YOLO
import cv2
from PIL import Image
from playsound import playsound
import threading
import picamera.array

# Load your trained YOLO model
model = YOLO("C:\\Users\\Keerthi\\Downloads\\best (2).pt")  # Adjust the path to your model

# Path to the distress call audio file (MPEG format)
audio_path = "/path/to/your/audio/file/distress_call.mp3"  # Adjust the path to your audio file

# Flag to indicate if audio is currently playing
is_playing = False

def play_audio():
    global is_playing
    is_playing = True
    playsound(audio_path)
    is_playing = False

# Initialize the Pi camera
with picamera.PiCamera() as camera:
    camera.resolution = (640, 480)  # Set the resolution
    camera.framerate = 24
    raw_capture = picamera.array.PiRGBArray(camera, size=camera.resolution)

    for frame in camera.capture_continuous(raw_capture, format="bgr", use_video_port=True):
        # Grab the current frame
        image = frame.array

        # Perform prediction on the current frame
        results = model(image, verbose=False)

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

        # Clear the stream for the next frame
        raw_capture.truncate(0)

        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Cleanup
cv2.destroyAllWindows()
