import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.models as models


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "animal_classifier_model.pth"
NUM_CLASSES = 90
IMAGE_SIZE = 224

# Human-readable labels for each class index (90 classes)
LABELS = [
    'antelope', 'badger', 'bat', 'bear', 'bee', 'beetle', 'bison', 'boar', 'butterfly', 'cat',
    'caterpillar', 'chimpanzee', 'cockroach', 'cow', 'coyote', 'crab', 'crow', 'deer', 'dog', 'dolphin',
    'donkey', 'dragonfly', 'duck', 'eagle', 'elephant', 'flamingo', 'fly', 'fox', 'goat', 'goldfish',
    'goose', 'gorilla', 'grasshopper', 'hamster', 'hare', 'hedgehog', 'hippopotamus', 'hornbill', 'horse', 'hummingbird',
    'hyena', 'jellyfish', 'kangaroo', 'koala', 'ladybugs', 'leopard', 'lion', 'lizard', 'lobster', 'mosquito',
    'moth', 'mouse', 'octopus', 'okapi', 'orangutan', 'otter', 'owl', 'ox', 'oyster', 'panda',
    'parrot', 'pelecaniformes', 'penguin', 'pig', 'pigeon', 'porcupine', 'possum', 'raccoon', 'rat', 'reindeer',
    'rhinoceros', 'sandpiper', 'seahorse', 'seal', 'shark', 'sheep', 'snake', 'sparrow', 'squid', 'squirrel',
    'starfish', 'swan', 'tiger', 'turkey', 'turtle', 'whale', 'wolf', 'wombat', 'woodpecker', 'zebra'
]

if len(LABELS) != NUM_CLASSES:
    print(f"Warning: LABELS length ({len(LABELS)}) != NUM_CLASSES ({NUM_CLASSES})")


# ============================================================
# FIND MODEL AUTOMATICALLY
# ============================================================

def find_model():
    """
    Search for the model without using any hard-coded
    username/home-directory path.
    """

    script_dir = Path(__file__).resolve().parent
    project_dir = script_dir.parent

    search_locations = [
        script_dir,
        project_dir,
        Path.cwd(),
    ]

    # First check common locations
    for location in search_locations:
        model_path = location / MODEL_NAME

        if model_path.is_file():
            return model_path

    # Then recursively search the project
    if project_dir.exists():
        matches = list(project_dir.rglob(MODEL_NAME))

        if matches:
            return matches[0]

    return None


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    model_path = find_model()

    if model_path is None:
        print()
        print("=" * 60)
        print("ERROR: MODEL FILE NOT FOUND")
        print("=" * 60)
        print()
        print(f"Looking for: {MODEL_NAME}")
        print()
        print("Put the model file somewhere inside your project.")
        print()
        print("Expected example:")
        print("biopixel/")
        print("├── application/")
        print("│   └── window.py")
        print("└── animal_classifier_model.pth")
        print()
        print("Files searched from:")
        print(f"  Script : {Path(__file__).resolve().parent}")
        print(f"  Project: {Path(__file__).resolve().parent.parent}")
        print()
        return None

    print(f"Model found:")
    print(f"  {model_path}")

    # Create EXACT architecture used during training
    model = models.resnet18(weights=None)

    model.fc = torch.nn.Linear(
        model.fc.in_features,
        NUM_CLASSES
    )

    try:

        checkpoint = torch.load(
            model_path,
            map_location=torch.device("cpu")
        )

        # Your .pth contains state_dict
        model.load_state_dict(checkpoint)

        model.eval()

        print("Model loaded successfully.")
        print(f"Classes: {NUM_CLASSES}")

        return model

    except Exception as e:

        print()
        print("=" * 60)
        print("ERROR LOADING MODEL")
        print("=" * 60)
        print(e)
        print()

        return None


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = load_model()

    if model is None:
        sys.exit(1)

    # --------------------------------------------------------
    # Open webcam
    # --------------------------------------------------------

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        print()
        print("ERROR: Cannot open webcam.")
        print("Try changing VideoCapture(0) to VideoCapture(1).")
        print()

        sys.exit(1)

    print()
    print("Camera started.")
    print("Press Q to quit.")
    print()

    # --------------------------------------------------------
    # Webcam loop
    # --------------------------------------------------------

    while True:

        ret, frame = cap.read()

        if not ret:
            print("ERROR: Could not read frame from camera.")
            break

        # Keep original frame for displaying
        display_frame = frame.copy()

        # Resize for model
        image = cv2.resize(
            frame,
            (IMAGE_SIZE, IMAGE_SIZE)
        )

        # OpenCV BGR -> RGB
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # uint8 -> float32
        image = image.astype(np.float32) / 255.0

        # NumPy -> Tensor
        tensor = torch.from_numpy(image)

        # HWC -> CHW
        tensor = tensor.permute(2, 0, 1)

        # Add batch dimension
        tensor = tensor.unsqueeze(0)

        # ----------------------------------------------------
        # Prediction
        # ----------------------------------------------------

        with torch.no_grad():

            output = model(tensor)

            probabilities = torch.softmax(
                output,
                dim=1
            )

            confidence, predicted = torch.max(
                probabilities,
                dim=1
            )

        class_index = predicted.item()
        confidence_value = confidence.item()

        # Map index -> human-readable label when available
        if 0 <= class_index < len(LABELS):
            label_name = LABELS[class_index]
        else:
            label_name = str(class_index)

        # ----------------------------------------------------
        # Display result
        # ----------------------------------------------------

        text = (
            f"Class: {label_name} ({class_index})   "
            f"Confidence: {confidence_value * 100:.2f}%"
        )

        cv2.putText(
            display_frame,
            text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow(
            "Animal Classifier",
            display_frame
        )

        # ----------------------------------------------------
        # Quit
        # ----------------------------------------------------

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

    # --------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------

    cap.release()
    cv2.destroyAllWindows()


# ============================================================
# PROGRAM ENTRY
# ============================================================

if __name__ == "__main__":
    main()