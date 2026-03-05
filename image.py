import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import SGDClassifier   # Faster than SVM
from sklearn.metrics import accuracy_score
import pickle

# Dataset path
dataset_path = "CAT_DOG_DATASET/assets"

images = []
labels = []

print("Loading dataset...")

max_images_per_class = 100   # LIMIT images (very important)

# Loop through images in the assets folder
count = 0
for filename in os.listdir(dataset_path):
    if count >= max_images_per_class * 2:  # limit total images
        break
        
    if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        continue
    
    img_path = os.path.join(dataset_path, filename)
    
    if os.path.isfile(img_path):
        img = cv2.imread(img_path)
        
        if img is not None:
            img = cv2.resize(img, (32, 32))  # smaller = faster
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = img.flatten()
            
            images.append(img)
            
            # Assign labels based on filename
            if "cat" in filename.lower():
                labels.append(0)  # Cat
            elif "dog" in filename.lower():
                labels.append(1)  # Dog
            else:
                continue  # Skip if not cat or dog
                
            count += 1

print("Total images loaded:", len(images))

# Convert to numpy arrays
X = np.array(images)
y = np.array(labels)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

print("Training model...")

# Faster classifier
model = SGDClassifier(max_iter=1000)

model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy * 100, "%")

# Save model
with open("cat_dog_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved as cat_dog_model.pkl")