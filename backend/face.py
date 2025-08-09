import face_recognition
import cv2
import os
import numpy as np
import time
import json
import logging
from threading import Thread
from queue import Queue
from datetime import datetime


class FaceRecognizer:
    def __init__(self, config_file="config.json"): # Corrected: __init__
        """Initialize the face recognizer with configuration"""
        self.load_config(config_file)
        self.setup_logging()
        self.known_face_encodings = []
        self.known_face_names = []
        self.frame_queue = Queue(maxsize=2)
        self.load_known_faces()

    def load_config(self, config_file):
        """Load configuration from JSON file"""
        try:
            with open(config_file) as f:
                self.config = json.load(f)
        except Exception as e:
            print(f"❌ Critical error loading config: {e}")
            raise

        # Validate configuration
        if not os.path.exists(self.config["known_faces_dir"]):
            os.makedirs(self.config["known_faces_dir"])

    def setup_logging(self):
        """Configure logging system"""
        log_level = {
            "debug": logging.DEBUG,
            "info": logging.INFO,
            "warning": logging.WARNING,
            "error": logging.ERROR,
            "critical": logging.CRITICAL
        }.get(self.config["logging"]["level"].lower(), logging.INFO)

        if self.config["logging"]["enabled"]:
            logging.basicConfig(
                filename=self.config["logging"]["file"],
                level=log_level,
                format='%(asctime)s - %(levelname)s - %(message)s'
            )
        self.logger = logging.getLogger(__name__) # Corrected: __name__

    def load_known_faces(self):
        """Load and encode known faces from directory"""
        print(f"🔍 Loading known faces from '{self.config['known_faces_dir']}'")
        self.logger.info(f"Loading known faces from {self.config['known_faces_dir']}")

        valid_extensions = (".jpg", ".jpeg", ".png", ".bmp")
        for filename in os.listdir(self.config["known_faces_dir"]):
            if filename.lower().endswith(valid_extensions):
                try:
                    image_path = os.path.join(self.config["known_faces_dir"], filename)
                    image = face_recognition.load_image_file(image_path)

                    # Try both models if first attempt fails
                    face_locations = face_recognition.face_locations(
                        image,
                        model=self.config["face_recognition"]["model"]
                    )

                    if not face_locations and self.config["face_recognition"]["alternate_model"]:
                        self.logger.info(f"Trying alternate model for {filename}")
                        face_locations = face_recognition.face_locations(
                            image,
                            model=self.config["face_recognition"]["alternate_model"]
                        )

                    if face_locations:
                        encodings = face_recognition.face_encodings(
                            image,
                            known_face_locations=face_locations,
                            num_jitters=self.config["face_recognition"]["jitter"]
                        )

                        if encodings:
                            self.known_face_encodings.append(encodings[0])
                            self.known_face_names.append(os.path.splitext(filename)[0])
                            self.logger.info(f"Loaded face: {os.path.splitext(filename)[0]}")
                        else:
                            self.logger.warning(f"No face encodings for {filename}")
                    else:
                        self.logger.warning(f"No face found in {filename}")
                except Exception as e:
                    self.logger.error(f"Error processing {filename}: {e}")
                    print(f"⚠ Error processing {filename}: {e}")

        if not self.known_face_encodings:
            self.logger.warning("No known faces loaded - operating in detection-only mode")

    def capture_frames(self):
        """Thread function to capture frames from camera"""
        video_capture = cv2.VideoCapture(0)
        if not video_capture.isOpened():
            self.logger.error("Failed to open webcam")
            raise RuntimeError("Could not open webcam")

        try:
            while True:
                ret, frame = video_capture.read()
                if not ret:
                    self.logger.error("Failed to read frame from webcam")
                    break

                if self.frame_queue.full():
                    self.frame_queue.get()
                self.frame_queue.put(frame)
        finally:
            video_capture.release()

    def process_frame(self, frame):
        """Process a single frame for face recognition"""
        # Resize frame for processing
        small_frame = cv2.resize(
            frame,
            (0, 0),
            fx=self.config["frame_resize_factor"],
            fy=self.config["frame_resize_factor"]
        )
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Detect faces in parallel with a timeout
        face_locations = face_recognition.face_locations(
            rgb_small_frame,
            model=self.config["face_recognition"]["model"]
        )

        # Compute encodings for detected faces
        face_encodings = []
        if face_locations:
            face_encodings = face_recognition.face_encodings(
                rgb_small_frame,
                face_locations,
                num_jitters=self.config["face_recognition"]["jitter"]
            )

        return face_locations, face_encodings

    def recognize_faces(self, frame, face_locations, face_encodings):
        """Recognize faces in a frame and return results"""
        current_recognition = {
            "known_faces": [],
            "unknown_faces": 0,
            "no_faces": len(face_locations) == 0
        }

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            name = "Unknown"
            box_color = self.config["colors"]["box_fail"]
            text_color = self.config["colors"]["text_fail"]

            if self.known_face_encodings:
                results = face_recognition.compare_faces(
                    self.known_face_encodings,
                    face_encoding,
                    tolerance=self.config["face_recognition"]["tolerance"]
                )

                if True in results:
                    best_match_index = np.argmin(
                        face_recognition.face_distance(self.known_face_encodings, face_encoding)
                    )
                    if results[best_match_index]:
                        name = self.known_face_names[best_match_index]
                        current_recognition["known_faces"].append(name)
                        box_color = self.config["colors"]["box_success"]
                        text_color = self.config["colors"]["text_success"]

            # Scale back to original frame size for drawing
            top = int(top / self.config["frame_resize_factor"])
            right = int(right / self.config["frame_resize_factor"])
            bottom = int(bottom / self.config["frame_resize_factor"])
            left = int(left / self.config["frame_resize_factor"])

            # Draw the box and label
            cv2.rectangle(frame, (left, top), (right, bottom), box_color, 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), box_color, cv2.FILLED)
            cv2.putText(
                frame, name, (left + 6, bottom - 6),
                cv2.FONT_HERSHEY_DUPLEX, 0.8, text_color, 1
            )

        if len(face_locations) > 0 and not current_recognition["known_faces"]:
            current_recognition["unknown_faces"] = len(face_locations)

        return frame, current_recognition

    def run(self):
        """Main execution loop"""
        print("🚀 Starting enhanced face recognition system")
        self.logger.info("Starting face recognition system")

        # Start frame capture in separate thread
        capture_thread = Thread(target=self.capture_frames, daemon=True)
        capture_thread.start()

        # State variables
        last_face_detection_time = time.time()
        unknown_face_only_start_time = None
        known_face_detected_time = None
        recognized_name = ""
        exit_reason = "User quit"

        try:
            while True:
                if self.frame_queue.empty():
                    time.sleep(0.1)
                    continue

                frame = self.frame_queue.get()
                if frame is None:
                    break

                face_locations, face_encodings = self.process_frame(frame)
                processed_frame, recognition = self.recognize_faces(
                    frame.copy(), face_locations, face_encodings
                )

                # Display the processed frame
                cv2.imshow("Enhanced Face Recognition", processed_frame)

                # --- Dynamic Closing Logic ---
                # 1. Known face detected and timeout
                if recognition["known_faces"]:
                    if known_face_detected_time is None:
                        known_face_detected_time = time.time()
                        recognized_name = recognition["known_faces"][0]
                        print(f"✅ Recognized: {recognized_name}")
                        self.logger.info(f"Recognized face: {recognized_name}")

                    elapsed = (time.time() - known_face_detected_time) * 1000
                    if elapsed >= self.config["display_durations"]["success"]:
                        exit_reason = f"Known face recognized: {recognized_name}"
                        self.logger.info(exit_reason)
                        break

                # Reset known face timer if no longer present
                elif known_face_detected_time is not None:
                    known_face_detected_time = None

                # 2. Only unknown faces detected continuously
                if recognition["unknown_faces"] > 0:
                    if unknown_face_only_start_time is None:
                        unknown_face_only_start_time = time.time()
                        print("⚠ Unrecognized face(s) detected - starting timer")
                        self.logger.info("Unknown face(s) detected")

                    elapsed = time.time() - unknown_face_only_start_time
                    if elapsed > self.config["timeouts"]["unknown_face"]:
                        exit_reason = "Only unknown faces detected continuously"
                        self.logger.info(exit_reason)
                        cv2.waitKey(self.config["display_durations"]["unknown"])
                        break
                else:
                    unknown_face_only_start_time = None

                # 3. No face detected timeout
                if recognition["no_faces"]:
                    elapsed = time.time() - last_face_detection_time
                    if elapsed > self.config["timeouts"]["no_face"]:
                        exit_reason = "No faces detected for timeout period"
                        self.logger.info(exit_reason)
                        cv2.waitKey(self.config["display_durations"]["no_face"])
                        break
                else:
                    last_face_detection_time = time.time()

                # 4. Check for user exit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    exit_reason = "User quit"
                    self.logger.info("User initiated exit")
                    break

        except Exception as e:
            exit_reason = f"Error: {str(e)}"
            self.logger.error(f"Runtime error: {e}")
            raise
        finally:
            cv2.destroyAllWindows()
            print(f"\n🏁 Program ended. Reason: {exit_reason}")
            self.logger.info(f"Program ended. Reason: {exit_reason}")


if __name__ == "__main__": # Corrected: __main__ and indentation
    try:
        recognizer = FaceRecognizer()
        recognizer.run()
    except Exception as e:
        print(f"❌ Fatal error: {e}")
        logging.error(f"Fatal error: {e}")