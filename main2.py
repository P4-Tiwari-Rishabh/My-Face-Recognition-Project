import cv2
import os
import numpy as np

# Paths
dataset_folder = "dataset"
test_folder = os.path.join(dataset_folder, "test") 
face_cascade_path = "haarcascade_frontalface_default.xml"  
output_size = (200, 200)  


face_cascade = cv2.CascadeClassifier(face_cascade_path)

def preprocess_image(img):
    
    if len(img.shape) == 3: 
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  

    img = cv2.equalizeHist(img)  
    return cv2.resize(img, output_size) 


recognizer = cv2.face.LBPHFaceRecognizer_create()
faces = []
labels = []
label_map = {"Rishabh": 0, "other_person": 1}

for subfolder in os.listdir(dataset_folder):
    subfolder_path = os.path.join(dataset_folder, subfolder)
    if os.path.isdir(subfolder_path) and subfolder in label_map:
        label = label_map[subfolder]
        for filename in os.listdir(subfolder_path):
            if filename.endswith((".jpg", ".png")):
                img_path = os.path.join(subfolder_path, filename)
                img = cv2.imread(img_path)

                if img is None:
                    print(f"Skipping corrupted image: {img_path}")
                    continue

                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                detected_faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))

                for (x, y, w, h) in detected_faces:
                    face_roi = gray[y:y + h, x:x + w]  # Extract face
                    processed_img = preprocess_image(face_roi)
                    faces.append(processed_img)
                    labels.append(label)

labels = np.array(labels)

# Train the model only if faces were detected
if faces:
    recognizer.train(faces, labels)
    print(" Model Training Completed!")
else:
    print(" No faces detected in training data. Training aborted.")

# Step 2: Test with images from the 'test' subfolder in the dataset
if not os.path.exists(test_folder):
    print(f" Error: Test folder '{test_folder}' not found!")
    exit(1)

for filename in os.listdir(test_folder):
    if filename.endswith((".jpg", ".png")):
        img_path = os.path.join(test_folder, filename)
        frame = cv2.imread(img_path)

        if frame is None:
            print(f"Skipping corrupted image: {img_path}")
            continue

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detected_faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))

        for (x, y, w, h) in detected_faces:
            face_roi = gray_frame[y:y + h, x:x + w]  # Already grayscale
            face_roi_resized = preprocess_image(face_roi)  # Resize the face region

            # Ensure the input shape is correct for prediction
            face_roi_resized = np.array(face_roi_resized, dtype=np.uint8)  # Convert to NumPy array

            label, confidence = recognizer.predict(face_roi_resized)

            if confidence < 50:  # Lower confidence threshold for better accuracy
                person_name = "Rishabh" if label == 0 else "Other Person"
            else:
                person_name = "Unknown"

            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 2)
            cv2.putText(frame, f"{person_name} ({confidence:.2f})", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # Display the resulting frame
        cv2.imshow(f"Face Recognition - {filename}", frame)
        cv2.waitKey(0)  # Wait for key press before moving to next image

cv2.destroyAllWindows()
print("✅ Face Recognition Stopped!")
