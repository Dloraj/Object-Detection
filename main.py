import cv2
import cvlib as cv
from cvlib.object_detection import draw_bbox
from gtts import gTTS
from playsound import playsound
from food_facts import food_facts

weights_path = r"C:\Users\Christian Jarold\Repository\ObjectDetection\object-detection-main\yolov3.weights"
config_path = r"C:\Users\Christian Jarold\Repository\ObjectDetection\object-detection-main\yolov3.cfg"
names_path = r"C:\Users\Christian Jarold\Repository\ObjectDetection\object-detection-main\coco.names"

# Patch cvlib to use local model files
cv.object_detection.weights_file_abs_path = weights_path
cv.object_detection.config_file_abs_path = config_path

def speech(text):
    print(text)
    language = "en"
    output = gTTS(text=text, lang=language, slow=False)
    output.save("./sounds/output.mp3")
    playsound("./sounds/output.mp3")

video = cv2.VideoCapture(0)
labels = []

while True:
    ret, frame = video.read()
    if not ret or frame is None:
        print("Error: Could not read frame from camera")
        break
    bbox, label, conf = cv.detect_common_objects(frame)
    output_image = draw_bbox(frame, bbox, label, conf)
    cv2.imshow("Detection", output_image)

    for item in label:
        if item not in labels:
            labels.append(item)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()

i = 0
new_sentence = []
for label in labels:
    if i == 0:
        new_sentence.append(f"I found a {label}, and, ")
    else:
        new_sentence.append(f"a {label},")
    i += 1

speech(" ".join(new_sentence))
speech("Here are the food facts I found for these items:")

for label in labels:
    try:
        print(f"\n\t{label.title()}")
        food_facts(label)
    except:
        print(f"No food facts for {label}")