import cv2
import os
import numpy as np

# Step 1: Resize and Preprocess Images
dataset_folder = "dataset"
output_size = (200, 200)  # Standardizing image size

def preprocess_image(img):
    """Ensure image is grayscale, normalize, and equalize histogram."""
    if len(img.shape) == 3:  # Check if the image is BGR
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # Convert to grayscale

    img = cv2.equalizeHist(img)  # Improve contrast
    return cv2.resize(img, output_size)

# Resize images and store in a dictionary
for subfolder in os.listdir(dataset_folder):
    subfolder_path = os.path.join(dataset_folder, subfolder)
    if os.path.isdir(subfolder_path):
        for filename in os.listdir(subfolder_path):
            if filename.endswith((".jpg", ".png")):
                img_path = os.path.join(subfolder_path, filename)
                img = cv2.imread(img_path)

                if img is None:
                    print(f"Skipping corrupted image: {img_path}")
                    continue

                processed_img = preprocess_image(img)
                cv2.imwrite(img_path, processed_img)  # Save processed image

print("✅ Image Preprocessing Completed!")

# Step 2: Face Recognition Training
recognizer = cv2.face.LBPHFaceRecognizer_create()
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

faces = []
labels = []
label_map = {"Rishabh": 0, "other_person": 1}  # Fixed mapping

# Load images and assign labels
for label, subfolder in label_map.items():
    subfolder_path = os.path.join(dataset_folder, label)
    if os.path.isdir(subfolder_path):
        for filename in os.listdir(subfolder_path):
            if filename.endswith((".jpg", ".png")):
                img_path = os.path.join(subfolder_path, filename)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

                if img is None:
                    print(f"Skipping corrupted image: {img_path}")
                    continue

                faces.append(img)
                labels.append(subfolder)

labels = np.array(labels)
recognizer.train(faces, labels)

print("✅ Model Training Completed!")

# Step 3: Real-time Face Recognition
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detected_faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))

    for (x, y, w, h) in detected_faces:
        face_roi = gray_frame[y:y + h, x:x + w]  # Already grayscale
        face_roi_resized = preprocess_image(face_roi)
        
        # Ensure correct shape
        face_roi_resized = np.array(face_roi_resized, dtype=np.uint8)
        face_roi_resized = cv2.resize(face_roi_resized, output_size)

        label, confidence = recognizer.predict(face_roi_resized)
        
        person_name = "Rishabh" if label == 0 else "other_person"
        
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 2)
        cv2.putText(frame, f"{person_name} ({confidence:.2f})", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # Press 'Esc' to exit
        break

cap.release()
cv2.destroyAllWindows()
print("✅ Face Recognition Stopped!")
