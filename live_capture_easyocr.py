import cv2
import easyocr
import os
import re
from datetime import datetime

# ==============================
# SETTINGS
# ==============================

# Change to 0 if this opens laptop camera instead of USB webcam
CAMERA_INDEX = 1

SAVE_FOLDER = "captured_plates"
os.makedirs(SAVE_FOLDER, exist_ok=True)


# ==============================
# CLEAN OCR TEXT
# ==============================

def clean_plate_text(text):
    text = text.upper()
    text = re.sub(r"[^A-Z0-9]", "", text)
    return text


# ==============================
# PREPROCESS IMAGE
# ==============================

def preprocess_plate_image(plate_image):
    gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)

    gray = cv2.resize(
        gray,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_CUBIC
    )

    gray = cv2.bilateralFilter(gray, 11, 17, 17)

    thresh = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        2
    )

    return thresh


# ==============================
# OCR FUNCTION
# ==============================

def detect_plate_text(reader, plate_crop):
    processed = preprocess_plate_image(plate_crop)

    all_results = []

    # Read processed image
    try:
        results1 = reader.readtext(
            processed,
            detail=1,
            paragraph=False,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        )
        all_results.extend(results1)
    except Exception as e:
        print("OCR error on processed image:", e)

    # Read original image also
    try:
        results2 = reader.readtext(
            plate_crop,
            detail=1,
            paragraph=False,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        )
        all_results.extend(results2)
    except Exception as e:
        print("OCR error on original image:", e)

    if len(all_results) == 0:
        return "", 0, processed

    detected_parts = []

    print("\nOCR Detected Results:")
    print("--------------------------------")

    for bbox, text, confidence in all_results:
        cleaned = clean_plate_text(text)

        print("Raw Text     :", text)
        print("Cleaned Text :", cleaned)
        print("Confidence   :", round(confidence, 3))
        print("Length       :", len(cleaned))
        print("--------------------------------")

        if cleaned:
            detected_parts.append({
                "text": cleaned,
                "confidence": confidence,
                "bbox": bbox
            })

    if len(detected_parts) == 0:
        return "", 0, processed

    # Sort text left to right
    detected_parts = sorted(
        detected_parts,
        key=lambda item: item["bbox"][0][0]
    )

    # Combine OCR parts
    combined_text = "".join([item["text"] for item in detected_parts])

    avg_confidence = sum(
        [item["confidence"] for item in detected_parts]
    ) / len(detected_parts)

    # Remove repeated duplicate if OCR read same plate twice
    # Example: MH12AB1234MH12AB1234
    half = len(combined_text) // 2
    if len(combined_text) % 2 == 0:
        first_half = combined_text[:half]
        second_half = combined_text[half:]
        if first_half == second_half:
            combined_text = first_half

    print("Combined Text:", combined_text)
    print("Average Confidence:", round(avg_confidence, 3))
    print("--------------------------------")

    return combined_text, avg_confidence, processed


# ==============================
# MAIN PROGRAM
# ==============================

def main():
    print("========================================")
    print(" Live Camera Capture + EasyOCR ANPR")
    print("========================================")

    print("Loading EasyOCR model...")
    reader = easyocr.Reader(["en"], gpu=False)
    print("EasyOCR loaded successfully")

    print("Opening camera...")

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("Camera not opened.")
        print("Try changing CAMERA_INDEX to 0 or 1.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("Camera opened successfully")
    print("----------------------------------------")
    print("Instructions:")
    print("1. Place number plate inside green box")
    print("2. Press S to capture and detect")
    print("3. Press Q to quit")
    print("----------------------------------------")

    last_plate = "Not Detected"
    last_confidence = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Could not read frame from camera.")
            break

        height, width, _ = frame.shape

        # Green box position
        x1 = int(width * 0.25)
        y1 = int(height * 0.38)
        x2 = int(width * 0.75)
        y2 = int(height * 0.62)

        display = frame.copy()

        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 3)

        cv2.putText(
            display,
            "Place Number Plate Inside Green Box",
            (x1, y1 - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            "Press S = Capture + Detect | Press Q = Quit",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            display,
            f"Last Plate: {last_plate}",
            (30, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )

        cv2.putText(
            display,
            f"Confidence: {last_confidence:.2f}",
            (30, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        cv2.imshow("Live ANPR EasyOCR", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("s"):
            plate_crop = frame[y1:y2, x1:x2]

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            original_path = os.path.join(
                SAVE_FOLDER,
                f"plate_original_{timestamp}.jpg"
            )

            processed_path = os.path.join(
                SAVE_FOLDER,
                f"plate_processed_{timestamp}.jpg"
            )

            cv2.imwrite(original_path, plate_crop)

            print("\n========================================")
            print("Plate captured")
            print("Saved original image:", original_path)
            print("Detecting plate text...")
            print("========================================")

            plate_text, confidence, processed = detect_plate_text(reader, plate_crop)

            cv2.imwrite(processed_path, processed)

            print("\n========================================")

            if plate_text:
                last_plate = plate_text
                last_confidence = confidence

                print("FINAL PLATE NUMBER :", plate_text)
                print("CONFIDENCE         :", round(confidence, 3))
            else:
                last_plate = "Not Detected"
                last_confidence = 0

                print("FINAL PLATE NUMBER : Not Detected")

            print("Saved processed image:", processed_path)
            print("========================================\n")

            try:
                cv2.imshow("Captured Plate", plate_crop)
                cv2.imshow("Processed Plate", processed)
            except:
                pass

        elif key == ord("q"):
            print("Closing program...")
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Program closed")


if __name__ == "__main__":
    main()