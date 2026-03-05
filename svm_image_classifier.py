# Import libraries
import numpy as np
import cv2
import matplotlib.pyplot as plt
import joblib
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# ======================================
# STEP 1: Create Automatic Dataset
# ======================================
print("Creating automatic dataset...")

digits = datasets.load_digits()  # Built-in dataset
data = digits.images
labels = digits.target

# Convert to binary classification (0-4 = Cat, 5-9 = Dog)
binary_labels = np.where(labels <= 4, 0, 1)

# Flatten images
data = data.reshape((data.shape[0], -1))

# ======================================
# STEP 2: Train Test Split
# ======================================
X_train, X_test, y_train, y_test = train_test_split(
    data, binary_labels, test_size=0.2, random_state=42
)

# ======================================
# STEP 3: Train SVM
# ======================================
print("Training SVM model...")
model = SVC(kernel='linear')
model.fit(X_train, y_train)

# ======================================
# STEP 4: Accuracy
# ======================================
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", round(accuracy * 100, 2), "%")

# ======================================
# STEP 5: Save Model
# ======================================
joblib.dump(model, "svm_model.pkl")
print("Model saved successfully!")

# ======================================
# STEP 6: Ask Image Path
# ======================================
image_path = input("Enter image path to predict: ")

img = cv2.imread(image_path)

if img is None:
    print("Invalid image path!")
else:
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_resized = cv2.resize(img_gray, (8, 8))  # digits dataset size
    img_flatten = img_resized.flatten().reshape(1, -1)

    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("Input Image")
    plt.axis("off")
    plt.show()

    prediction = model.predict(img_flatten)

    if prediction[0] == 0:
        print("Prediction: Cat 🐱")
    else:
        print("Prediction: Dog 🐶")