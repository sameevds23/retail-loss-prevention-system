import streamlit as st
import cv2
import tempfile
from ultralytics import YOLO

# Page configuration
st.set_page_config(
    page_title="Retail Loss Prevention System",
    page_icon="🛡️",
    layout="wide"
)

# Dashboard title
st.title("Retail Loss Prevention System")
st.write("Upload a CCTV video to detect people.")

# Video upload
uploaded_file = st.file_uploader(
    "Upload CCTV Video",
    type=["mp4", "avi", "mov"]
)

if uploaded_file is not None:

    st.success("Video uploaded successfully!")

    # Save uploaded video temporarily
    file_extension = uploaded_file.name.split(".")[-1]

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix="." + file_extension
    ) as temp_video:

        temp_video.write(uploaded_file.getvalue())
        video_path = temp_video.name

    # Open video using OpenCV
    cap = cv2.VideoCapture(video_path)

    if cap.isOpened():

        st.success("OpenCV successfully opened the video!")

        # Load YOLO model
        model = YOLO("yolo11n.pt")

        st.success("YOLO model loaded successfully!")

        # Get total frames
        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        st.subheader("Person Detection and Zone Monitoring")

        # Dashboard display areas
        video_display = st.empty()
        progress_bar = st.progress(0)

        frame_count = 0
        alert_count = 0

        # Process entire video
        while True:

            ret, frame = cap.read()

            if not ret:
                break

            # YOLO person detection with ByteTrack
            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=[0],
                verbose=False
            )

            # Draw bounding boxes and tracking IDs
            detected_frame = results[0].plot()

            # Get frame dimensions
            height, width = frame.shape[:2]

            # Define fixed rectangular restricted zone
            x1 = int(width * 0.25)
            y1 = int(height * 0.25)
            x2 = int(width * 0.75)
            y2 = int(height * 0.75)

            # Draw restricted zone
            cv2.rectangle(
                detected_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3
            )

            cv2.putText(
                detected_frame,
                "RESTRICTED ZONE",
                (x1, max(y1 - 10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Check if a person enters the zone
            person_inside = False

            if results[0].boxes is not None:

                boxes = results[0].boxes.xyxy.cpu().numpy()

                for box in boxes:

                    # Get person's bounding box
                    px1, py1, px2, py2 = map(int, box)

                    # Calculate bottom-centre point
                    foot_x = (px1 + px2) // 2
                    foot_y = py2

                    # Check if person is inside zone
                    if (
                        x1 <= foot_x <= x2
                        and y1 <= foot_y <= y2
                    ):
                        person_inside = True

            # Display alert
            if person_inside:

                alert_count += 1

                cv2.putText(
                    detected_frame,
                    "ALERT: PERSON IN RESTRICTED ZONE!",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            # Convert BGR to RGB
            detected_frame = cv2.cvtColor(
                detected_frame,
                cv2.COLOR_BGR2RGB
            )

            # Display processed frame
            video_display.image(
                detected_frame,
                caption="YOLO + ByteTrack + Zone Monitoring"
            )

            # Update frame count
            frame_count += 1

            # Update progress bar
            if total_frames > 0:

                progress = min(
                    frame_count / total_frames,
                    1.0
                )

                progress_bar.progress(progress)

        # Release video
        cap.release()

        # Final results
        st.success("Video processing completed!")

        st.write("Total frames processed:", frame_count)

        st.write("Frames containing a zone alert:", alert_count)

    else:
        st.error("Unable to read the video.")