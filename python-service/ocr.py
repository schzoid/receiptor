import cv2
import pytesseract
from pathlib import Path
from pytesseract import Output
import numpy as np

tesseract_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
pytesseract.pytesseract.tesseract_cmd = tesseract_path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = PROJECT_ROOT / "sample-data"
OUTPUT_DIR = PROJECT_ROOT / "python-service" / "results"

images = ["1000.jpeg", "1002.png", "1004.png"]

def deskew_image(img):

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 100)

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold = 40,
        minLineLength = 60,
        maxLineGap = 15
    )

    angles = []

    if lines is not None:
        for line in lines.reshape(-1, 4):

            x1, y1, x2, y2 = line

            angle = np.degrees(
                np.arctan2(y2 - y1, x2 - x1)
            )

            if -20 < angle < 20:
                angles.append(angle)

    if not angles:
        return img.copy(), 0.0

    skew_angle = float(np.median(angles))

    height, width = img.shape[:2]
    center = (width / 2, height / 2)

    rotation_matrix = cv2.getRotationMatrix2D(
        center,
        skew_angle,
        1.0
    )

    cos = abs(rotation_matrix[0, 0])
    sin = abs(rotation_matrix[0, 1])

    new_width = int(height * sin + width * cos)
    new_height = int(height * cos + width * sin)

    rotation_matrix[0, 2] += (new_width / 2) - center[0]
    rotation_matrix[1, 2] += (new_height / 2) - center[1]

    deskewed = cv2.warpAffine(
        img,
        rotation_matrix,
        (new_width, new_height),
        flags=cv2.INTER_CUBIC,
        borderValue=(255, 255, 255)
    )

    return deskewed, skew_angle

def preprocess_image(img):

    # Grayscale image
    grayscale = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    # Only CLAHE
    clahe_gray = clahe.apply(grayscale)

    blurred = cv2.GaussianBlur(grayscale, (3, 3), 0)
    clahe_blurred = cv2.GaussianBlur(clahe_gray, (3, 3), 0)

    # CLAHE with Adaptive, without Gaussian Blur
    clahe_adaptive = cv2.adaptiveThreshold(
        clahe_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        15
    )

    # CLAHE with Gaussian Blur and Adaptive
    clahe_adaptive_blurred = cv2.adaptiveThreshold(
        clahe_blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        15
    )

    # CLAHE with OTSU, without Gaussian Blur
    _ , clahe_otsu = cv2.threshold(
        clahe_gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # CLAHE with Gaussian Blur and Otsu
    _ , clahe_otsu_blurred = cv2.threshold(
        clahe_blurred,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    
    # Otsu without Gaussian Blur
    _ , otsu = cv2.threshold(
        grayscale,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Otsu with Gaussian Blur
    _ , otsu_blurred = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Adaptive without Gaussian Blur
    adaptive = cv2.adaptiveThreshold(
        grayscale,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        15
    )

    # Adaptive with Gaussian Blur
    adaptive_blurred = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        15
    )

    return {
        "Grayscale": grayscale,
        "CLAHE": clahe_gray,
        "CLAHE_Blurred": clahe_blurred,
        "CLAHE_Otsu": clahe_otsu,
        "CLAHE_Otsu_Blurred": clahe_otsu_blurred,
        "CLAHE_Adaptive": clahe_adaptive,
        "CLAHE_Adaptive_Blurred": clahe_adaptive_blurred,
        "Otsu": otsu,
        "Otsu_Blurred": otsu_blurred,
        "Adaptive": adaptive,
        "Adaptive_Blurred": adaptive_blurred
    }

def calculate_confidence(img):

    data = pytesseract.image_to_data(
        img,
        lang="tur+eng",
        config="--psm 6",
        output_type=Output.DICT
    )

    confidences = []

    for i in range(len(data["text"])):

        text = data["text"][i].strip()
        confidence = float(data["conf"][i])
        if text and confidence >= 0:
            confidences.append(confidence)

    if not confidences:
        return 0, 0

    avg_confidence = sum(confidences) / len(confidences)
    word_count = len(confidences)

    return avg_confidence, word_count

def select_best_method(img):

    processed_img = preprocess_image(img)
    results = {}

    for method_name, processed_image in processed_img.items():

        confidence, word_count = calculate_confidence(processed_image)

        results[method_name] = {
            "confidence": confidence,
            "word_count": word_count
        }
    word_counts = [
        result["word_count"] for result in results.values()
    ]

    median_words = np.median(word_counts)
    reference_words = median_words * 1.5

    print(f"\nMedian words: {median_words}")
    print(f"Reference words: {reference_words}\n")

    scores = {}

    for method_name, result in results.items():
        confidence = result["confidence"]
        word_count = result["word_count"]

        coverage = min(word_count / reference_words, 1.0) if reference_words > 0 else 0
        score = 0.8 * (confidence/100) + 0.2 * coverage

        scores[method_name] = score

        print(f"{method_name}:")
        print(f"  Confidence: {confidence:.2f}")
        print(f"  Word Count: {word_count}")
        print(f"  Coverage: {coverage:.2f}")
        print(f"  Final Score: {score:.3f}")
        print("----------------------")

    best_method = max(scores, key=scores.get)
    return processed_img[best_method], best_method

if __name__ == "__main__":

    for image in images:

        image_path = SAMPLE_DIR / f"{image}"
        img = cv2.imread(str(image_path))

        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        # Deskew image
        deskewed_img, skew_angle = deskew_image(img)

        print(f"\n Detected Rotation : {skew_angle:.2f} degrees")

        best_image, method = select_best_method(deskewed_img)

        print(f"\n Selected Method : {method}")

        extracted_text = pytesseract.image_to_string(
            best_image,
            lang="tur+eng",
            config="--psm 6",
        )

        print("\n Extracted Text:")
        print(extracted_text)

        output_path = OUTPUT_DIR / f"{image_path.stem}_{method}.png"
        cv2.imwrite(str(output_path), best_image)
