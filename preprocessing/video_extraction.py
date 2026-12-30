import cv2
import os

# Step 1: Video location
video_path = "sample_video.mp4"

# Step 2: Open video
video = cv2.VideoCapture(video_path)

if not video.isOpened():
    print("Error: Cannot open video!")
    raise SystemExit

print("Video opened successfully!")

# Step 3: Get video information
fps = video.get(cv2.CAP_PROP_FPS)

total_frames = int(
    video.get(cv2.CAP_PROP_FRAME_COUNT)
)

width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

duration = total_frames / fps if fps > 0 else 0

print("FPS:", fps)
print("Total Frames:", total_frames)
print("Video Width:", width)
print("Video Height:", height)
print("Duration:", round(duration, 2), "seconds")

# Step 4: Create output folder
output_folder = "outputs/extracted_frames"

os.makedirs(output_folder, exist_ok=True)

# Step 5: Extract one frame every second
interval_seconds = 1

frame_interval = max(
    1, round(fps * interval_seconds)
)

frame_number = 0
saved_count = 0

while True:

    success, frame = video.read()

    if not success:
        break

    if frame_number % frame_interval == 0:

        filename = os.path.join(
            output_folder,
            f"frame_{saved_count:04d}.jpg"
        )

        cv2.imwrite(filename, frame)

        saved_count += 1

    frame_number += 1

# Step 6: Release video
video.release()

print("--------------------------------")
print("Video extraction completed!")
print("Total frames processed:", frame_number)
print("Frames saved:", saved_count)
print("Output folder:", output_folder)