import streamlit as st
import cv2
import tempfile
from ultralytics import YOLO
from sort import *

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(layout="wide", page_title="People Counter App", page_icon="👣")

st.title("👣 Footfall Counter")
st.write("Upload your video to automatically detect and count people moving in and out using YOLO + SORT tracking.")

# -------------------------------
# SESSION STATE INITIALIZATION
# -------------------------------
if 'show_demo_gifs' not in st.session_state:
    st.session_state.show_demo_gifs = True
if 'processing_done' not in st.session_state:
    st.session_state.processing_done = False

# -------------------------------
# TABS
# -------------------------------
tab1, tab2 = st.tabs(["Main Screen", "Additional Settings (Mask & Overlay)"])

with tab2:
    st.subheader("🧩 Upload Custom Mask & Overlay")
    colA, colB = st.columns(2)
    with colA:
        mask_file = st.file_uploader("Upload Mask Image", type=["png", "jpg"], key="mask_uploader")
    with colB:
        graphics_file = st.file_uploader("Upload Overlay Graphics", type=["png"], key="graphics_uploader")
    st.info("You can optionally add a region mask and overlay graphics to customize the counting area and visuals.")

# -------------------------------
# CHECK FOR USER INTERACTIONS TO HIDE DEMO GIFS
# -------------------------------
st.sidebar.title("User Configuration")
video_file = st.sidebar.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"], key="video_uploader")

mask_uploaded = st.session_state.get('mask_uploader', None) is not None
graphics_uploaded = st.session_state.get('graphics_uploader', None) is not None

if (video_file is not None) or mask_uploaded or graphics_uploaded:
    st.session_state.show_demo_gifs = False

# -------------------------------
# DEFAULT PLACEHOLDERS (Conditional Display)
# -------------------------------
col1, col2 = st.columns(2)

# Create placeholders for real-time video display
original_placeholder = col1.empty()
processed_placeholder = col2.empty()

# Only show demo GIFs if no video has been processed and no settings changed
if st.session_state.show_demo_gifs:
    original_placeholder.image("people.gif", caption="Sample Input", width='stretch')
    processed_placeholder.image("results.gif", caption="Sample Output", width='stretch')

st.sidebar.header("Upload & Settings")
model_choice = st.sidebar.selectbox("Model", ["yolo11n.pt", "yolo11s.pt"])
confidence_threshold = st.sidebar.slider("Detection Confidence", 0.1, 1.0, 0.3, 0.05)
if not video_file and confidence_threshold != 0.3:
    st.warning("⚠️ Please upload a video first to process with these settings!")


# -------------------------------
# FUNCTION HELPERS
# -------------------------------
def overlayPNG(imgBack, imgFront, pos=[0, 0]):
    hf, wf, cf = imgFront.shape
    hb, wb, cb = imgBack.shape
    x1, y1 = max(pos[0], 0), max(pos[1], 0)
    x2, y2 = min(pos[0] + wf, wb), min(pos[1] + hf, hb)
    if wf <= 0 or hf <= 0:
        return imgBack
    alpha = imgFront[:hf, :wf, 3] / 255.0
    for c in range(3):
        imgBack[y1:y2, x1:x2, c] = (
                imgBack[y1:y2, x1:x2, c] * (1 - alpha) + imgFront[:hf, :wf, c] * alpha
        )
    return imgBack


def draw_text(img, text, pos, color=(255, 255, 255), scale=0.8):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def process_video_frame(frame, model, tracker, mask, graphics_top, totalCountUp, totalCountDown, limitsUp, limitsDown,
                        confidence_threshold):
    """Process a single frame and return the processed frame"""
    # Mask region if provided
    if mask is not None:
        imgRegion = cv2.bitwise_and(frame, frame, mask=mask)
    else:
        imgRegion = frame

    if graphics_top is not None:
        frame = overlayPNG(frame, graphics_top, (730, 0))

    results = model(imgRegion, stream=True, verbose=False)
    detections = np.empty((0, 5))

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            if model.names[cls] != "person":
                continue
            conf = float(box.conf[0])
            if conf < confidence_threshold:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detections = np.vstack((detections, np.array([x1, y1, x2, y2, conf])))

    tracked = tracker.update(detections)

    cv2.line(frame, (limitsUp[0], limitsUp[1]), (limitsUp[2], limitsUp[3]), (0, 0, 255), 4)
    cv2.line(frame, (limitsDown[0], limitsDown[1]), (limitsDown[2], limitsDown[3]), (0, 0, 255), 4)

    for x1, y1, x2, y2, track_id in tracked:
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        cx, cy = x1 + (x2 - x1) // 2, y1 + (y2 - y1) // 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 180), 3)
        draw_text(frame, f'ID {int(track_id)}', (x1, y1 - 10))

        if limitsUp[0] < cx < limitsUp[2] and abs(cy - limitsUp[1]) < 15 and track_id not in totalCountUp:
            totalCountUp.append(track_id)
            cv2.line(frame, (limitsUp[0], limitsUp[1]), (limitsUp[2], limitsUp[3]), (0, 255, 0), 5)

        if limitsDown[0] < cx < limitsDown[2] and abs(cy - limitsDown[1]) < 15 and track_id not in totalCountDown:
            totalCountDown.append(track_id)
            cv2.line(frame, (limitsDown[0], limitsDown[1]), (limitsDown[2], limitsDown[3]), (0, 255, 0), 5)

    return frame, totalCountUp, totalCountDown


# -------------------------------
# START PROCESSING WHEN VIDEO UPLOADED
# -------------------------------
if video_file and not st.session_state.processing_done:
    # Save uploaded video
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(video_file.read())
    video_path = tfile.name

    # Load mask and overlay if provided
    mask, graphics_top = None, None
    if 'mask_uploader' in st.session_state and st.session_state.mask_uploader is not None:
        mask_bytes = np.asarray(bytearray(st.session_state.mask_uploader.read()), dtype=np.uint8)
        mask = cv2.imdecode(mask_bytes, cv2.IMREAD_GRAYSCALE)
        st.session_state.mask_uploader.seek(0)

    if 'graphics_uploader' in st.session_state and st.session_state.graphics_uploader is not None:
        graphics_bytes = np.asarray(bytearray(st.session_state.graphics_uploader.read()), dtype=np.uint8)
        graphics_top = cv2.imdecode(graphics_bytes, cv2.IMREAD_UNCHANGED)
        st.session_state.graphics_uploader.seek(0)

    # Initialize model and tracker
    model = YOLO(model_choice)
    tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

    limitsUp = [103, 161, 296, 161]
    limitsDown = [527, 489, 735, 489]
    totalCountUp, totalCountDown = [], []

    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    # Setup progress bar
    progress_bar = st.sidebar.progress(0)
    status_text = st.sidebar.empty()

    # Create temporary file for output video
    out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (int(cap.get(3)), int(cap.get(4))))

    frame_no = 0
    start_time = time.time()

    # Process video frame by frame and display in real-time
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_no += 1

        # Display original frame
        original_frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        original_placeholder.image(original_frame_rgb, caption=f"Original Frame", width='stretch')

        # Process frame
        processed_frame, totalCountUp, totalCountDown = process_video_frame(
            frame.copy(), model, tracker, mask, graphics_top,
            totalCountUp, totalCountDown, limitsUp, limitsDown, confidence_threshold)

        # Display processed frame
        processed_frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
        processed_placeholder.image(processed_frame_rgb, caption=f"Processed Frame", width='stretch')

        # Write to output video
        out.write(processed_frame)

        # Update progress
        if frame_no % 5 == 0:  # Update progress every 5 frames for better performance
            progress = int((frame_no / frame_count) * 100)
            progress_bar.progress(progress)
            status_text.text(f"Processing {progress}% - UP: {len(totalCountUp)} | DOWN: {len(totalCountDown)}")

    # Cleanup
    cap.release()
    out.release()

    # Update session state
    st.session_state.processing_done = True

    status_text.text("✅ Completed!")
    st.sidebar.success(f"Processing finished! Total: UP {len(totalCountUp)} | DOWN {len(totalCountDown)}")

    # Show download button after processing
    st.sidebar.download_button(
        "⬇️ Download Processed Video",
        data=open(out_path, "rb").read(),
        file_name="footfall_output.mp4",
        mime="video/mp4",
    )

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #111F68; margin-top: 2rem;'>
    <p>Made by <a href='https://techtics.ai' target='_blank' style='color: #042AFF; text-decoration: none; font-weight: bold;'>Techtics.ai</a></p>
</div>
""", unsafe_allow_html=True)
