from pathlib import Path
import math
import traceback

import cv2
import mediapipe as mp
import numpy as np


# ============================================================
# FILE LOCATIONS
# ============================================================

# This assumes this Python file is inside:
#
# facedetection/
# ├── main.py
# ├── input/
# │   └── person.jpg
# ├── model/
# │   └── face_landmarker.task
# └── output/
#
BASE_DIR = Path(__file__).resolve().parent

INPUT_IMAGE = BASE_DIR / "input" / "StockPhoto.jpg"
MODEL_FILE = BASE_DIR / "model" / "face_landmarker.task"

OUTPUT_FOLDER = BASE_DIR / "output"

OUTPUT_ORIGINAL_LANDMARKS = (
    OUTPUT_FOLDER / "person_original_midline.jpg"
)

OUTPUT_ALIGNED_IMAGE = (
    OUTPUT_FOLDER / "person_aligned.jpg"
)


# ============================================================
# MEDIAPIPE LANDMARK INDICES
# ============================================================

# Approximate central facial landmarks.
#
# These are used to estimate the photographic soft-tissue
# facial midline.
#
# Landmark descriptions are approximate because MediaPipe
# landmarks are mesh vertices, not clinical anatomical points.
MIDLINE_LANDMARK_INDICES = (
    10,   # upper forehead
    168,  # between-eye / glabella region
    6,    # upper nasal bridge
    1,    # nose tip
    2,    # lower nose region
    13,   # upper lip centre
    14,   # lower lip centre
    152,  # chin
)


# ============================================================
# COORDINATE FUNCTIONS
# ============================================================

def normalized_to_pixel(
    landmark,
    image_width: int,
    image_height: int,
) -> tuple[int, int]:
    """
    Convert a normalized MediaPipe landmark coordinate
    into an integer OpenCV pixel coordinate.
    """
    x = int(round(landmark.x * image_width))
    y = int(round(landmark.y * image_height))

    # Keep coordinates inside the image.
    x = max(0, min(x, image_width - 1))
    y = max(0, min(y, image_height - 1))

    return x, y


def get_landmark_pixels(
    face_landmarks,
    indices: tuple[int, ...],
    image_width: int,
    image_height: int,
) -> np.ndarray:
    """
    Convert selected MediaPipe landmarks into an N x 2
    NumPy array of floating-point pixel coordinates.
    """
    points: list[tuple[float, float]] = []

    for index in indices:
        if index >= len(face_landmarks):
            raise ValueError(
                f"Landmark index {index} is unavailable. "
                f"The result contains "
                f"{len(face_landmarks)} landmarks."
            )

        landmark = face_landmarks[index]

        x = landmark.x * image_width
        y = landmark.y * image_height

        points.append((x, y))

    return np.asarray(
        points,
        dtype=np.float64,
    )


# ============================================================
# MIDLINE CALCULATION
# ============================================================

def fit_face_midline(
    points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit a straight line through the selected facial landmarks
    using principal component analysis.

    Returns:
        center:
            A point lying on the fitted line.

        direction:
            A normalized line direction vector [dx, dy].
    """
    if points.ndim != 2:
        raise ValueError(
            "Points must be a two-dimensional NumPy array."
        )

    if points.shape[1] != 2:
        raise ValueError(
            "Points must have shape N x 2."
        )

    if len(points) < 2:
        raise ValueError(
            "At least two points are required "
            "to calculate a midline."
        )

    center = points.mean(axis=0)
    centered_points = points - center

    _, singular_values, right_singular_vectors = np.linalg.svd(
        centered_points,
        full_matrices=False,
    )

    if singular_values[0] <= 0:
        raise ValueError(
            "Could not determine a valid midline direction."
        )

    direction = right_singular_vectors[0]

    # Keep the vector pointing toward the bottom of the image.
    # This gives consistent angle signs.
    if direction[1] < 0:
        direction = -direction

    direction_length = np.linalg.norm(direction)

    if direction_length == 0:
        raise ValueError(
            "The calculated midline direction has zero length."
        )

    direction = direction / direction_length

    return center, direction


def calculate_midline_angle(
    direction: np.ndarray,
) -> float:
    """
    Calculate the signed deviation of a line from image vertical.

    Results:
        0 degrees:
            The midline is vertical.

        Positive:
            The midline moves right as it moves downward.

        Negative:
            The midline moves left as it moves downward.
    """
    if direction.shape != (2,):
        raise ValueError(
            "Direction must contain exactly two values."
        )

    dx = float(direction[0])
    dy = float(direction[1])

    return math.degrees(
        math.atan2(dx, dy)
    )


def calculate_line_fit_error(
    points: np.ndarray,
    center: np.ndarray,
    direction: np.ndarray,
) -> float:
    """
    Calculate the root-mean-square perpendicular distance
    between the selected points and the fitted midline.

    The result is measured in image pixels.
    """
    relative_points = points - center

    # A perpendicular vector to [dx, dy].
    perpendicular = np.array(
        [-direction[1], direction[0]],
        dtype=np.float64,
    )

    distances = relative_points @ perpendicular

    mean_squared_distance = np.mean(
        distances ** 2
    )

    return float(
        math.sqrt(mean_squared_distance)
    )


# ============================================================
# ROTATION FUNCTIONS
# ============================================================

def rotate_image_without_cropping(
    image: np.ndarray,
    correction_angle_degrees: float,
    center: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Rotate an image and enlarge the canvas to prevent cropping.

    Returns:
        rotated_image
        rotation_matrix
    """
    if image is None or image.size == 0:
        raise ValueError(
            "Cannot rotate an empty image."
        )

    image_height, image_width = image.shape[:2]

    rotation_matrix = cv2.getRotationMatrix2D(
        center=center,
        angle=correction_angle_degrees,
        scale=1.0,
    )

    cosine = abs(rotation_matrix[0, 0])
    sine = abs(rotation_matrix[0, 1])

    new_width = int(
        math.ceil(
            image_height * sine
            + image_width * cosine
        )
    )

    new_height = int(
        math.ceil(
            image_height * cosine
            + image_width * sine
        )
    )

    # Move the rotated image into the centre of the new canvas.
    rotation_matrix[0, 2] += (
        new_width / 2.0
        - center[0]
    )

    rotation_matrix[1, 2] += (
        new_height / 2.0
        - center[1]
    )

    rotated_image = cv2.warpAffine(
        src=image,
        M=rotation_matrix,
        dsize=(new_width, new_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )

    return rotated_image, rotation_matrix


def transform_points(
    points: np.ndarray,
    affine_matrix: np.ndarray,
) -> np.ndarray:
    """
    Apply a 2 x 3 affine transformation to an N x 2
    array of points.
    """
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(
            "Points must have shape N x 2."
        )

    if affine_matrix.shape != (2, 3):
        raise ValueError(
            "Affine matrix must have shape 2 x 3."
        )

    ones = np.ones(
        shape=(len(points), 1),
        dtype=np.float64,
    )

    homogeneous_points = np.hstack(
        (points, ones)
    )

    transformed_points = (
        homogeneous_points @ affine_matrix.T
    )

    return transformed_points


# ============================================================
# DRAWING FUNCTIONS
# ============================================================

def draw_points(
    image: np.ndarray,
    points: np.ndarray,
    radius: int = 6,
) -> None:
    """
    Draw selected landmark points onto an image.
    """
    image_height, image_width = image.shape[:2]

    for point in points:
        x = int(round(point[0]))
        y = int(round(point[1]))

        if (
            0 <= x < image_width
            and 0 <= y < image_height
        ):
            cv2.circle(
                image,
                center=(x, y),
                radius=radius,
                color=(0, 255, 0),
                thickness=-1,
                lineType=cv2.LINE_AA,
            )


def draw_midline(
    image: np.ndarray,
    center: np.ndarray,
    direction: np.ndarray,
) -> None:
    """
    Draw the fitted facial midline across the image.
    """
    image_height, image_width = image.shape[:2]

    line_length = math.hypot(
        image_width,
        image_height,
    )

    point_1 = center - direction * line_length
    point_2 = center + direction * line_length

    x1 = int(round(point_1[0]))
    y1 = int(round(point_1[1]))

    x2 = int(round(point_2[0]))
    y2 = int(round(point_2[1]))

    cv2.line(
        image,
        pt1=(x1, y1),
        pt2=(x2, y2),
        color=(0, 0, 255),
        thickness=3,
        lineType=cv2.LINE_AA,
    )


def draw_vertical_reference(
    image: np.ndarray,
    x_position: float,
) -> None:
    """
    Draw a vertical reference line through the fitted
    facial midline centre.
    """
    image_height = image.shape[0]
    x = int(round(x_position))

    cv2.line(
        image,
        pt1=(x, 0),
        pt2=(x, image_height - 1),
        color=(255, 0, 0),
        thickness=2,
        lineType=cv2.LINE_AA,
    )


def draw_angle_text(
    image: np.ndarray,
    angle: float,
    fit_error: float,
    prefix: str,
) -> None:
    """
    Draw angle and line-fit information onto the image.
    """
    first_line = (
        f"{prefix} angle: {angle:.2f} degrees"
    )

    second_line = (
        f"Midline fit RMS error: {fit_error:.2f} px"
    )

    cv2.putText(
        image,
        text=first_line,
        org=(30, 45),
        fontFace=cv2.FONT_HERSHEY_SIMPLEX,
        fontScale=0.9,
        color=(0, 0, 0),
        thickness=4,
        lineType=cv2.LINE_AA,
    )

    cv2.putText(
        image,
        text=first_line,
        org=(30, 45),
        fontFace=cv2.FONT_HERSHEY_SIMPLEX,
        fontScale=0.9,
        color=(255, 255, 255),
        thickness=2,
        lineType=cv2.LINE_AA,
    )

    cv2.putText(
        image,
        text=second_line,
        org=(30, 85),
        fontFace=cv2.FONT_HERSHEY_SIMPLEX,
        fontScale=0.75,
        color=(0, 0, 0),
        thickness=4,
        lineType=cv2.LINE_AA,
    )

    cv2.putText(
        image,
        text=second_line,
        org=(30, 85),
        fontFace=cv2.FONT_HERSHEY_SIMPLEX,
        fontScale=0.75,
        color=(255, 255, 255),
        thickness=2,
        lineType=cv2.LINE_AA,
    )


# ============================================================
# FILE SAVING
# ============================================================

def save_image(
    output_path: Path,
    image: np.ndarray,
) -> None:
    """
    Save an OpenCV image and confirm that the file exists.
    """
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    success = cv2.imwrite(
        str(output_path),
        image,
    )

    if not success:
        raise RuntimeError(
            f"OpenCV could not save the image: "
            f"{output_path}"
        )

    if not output_path.exists():
        raise RuntimeError(
            "OpenCV reported that the image was saved, "
            f"but the file was not found: {output_path}"
        )


# ============================================================
# MAIN PROGRAM
# ============================================================

def main() -> None:
    print("=" * 60)
    print("FACE MIDLINE ALIGNMENT")
    print("=" * 60)

    print(f"Working directory: {Path.cwd()}")
    print(f"Program directory: {BASE_DIR}")
    print(f"Input image: {INPUT_IMAGE}")
    print(f"Model file: {MODEL_FILE}")
    print(f"Output folder: {OUTPUT_FOLDER}")
    print()

    # --------------------------------------------------------
    # Validate input files
    # --------------------------------------------------------

    if not INPUT_IMAGE.exists():
        raise FileNotFoundError(
            f"Input image was not found:\n"
            f"{INPUT_IMAGE}"
        )

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"MediaPipe model was not found:\n"
            f"{MODEL_FILE}"
        )

    # --------------------------------------------------------
    # Read image
    # --------------------------------------------------------

    print("Reading input image...")

    image_bgr = cv2.imread(
        str(INPUT_IMAGE)
    )

    if image_bgr is None:
        raise RuntimeError(
            f"OpenCV could not open the image:\n"
            f"{INPUT_IMAGE}"
        )

    image_height, image_width = image_bgr.shape[:2]

    print(
        f"Image dimensions: "
        f"{image_width} x {image_height}"
    )

    # OpenCV uses BGR.
    # MediaPipe expects RGB/SRGB.
    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB,
    )

    mediapipe_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=image_rgb,
    )

    # --------------------------------------------------------
    # Configure MediaPipe Face Landmarker
    # --------------------------------------------------------

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_FILE),
        ),
        running_mode=(
            mp.tasks.vision.RunningMode.IMAGE
        ),
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )

    # --------------------------------------------------------
    # Detect facial landmarks
    # --------------------------------------------------------

    print("Loading MediaPipe model...")

    with (
        mp.tasks.vision.FaceLandmarker
        .create_from_options(options)
    ) as face_landmarker:
        print("Detecting face landmarks...")

        result = face_landmarker.detect(
            mediapipe_image
        )

    if not result.face_landmarks:
        raise RuntimeError(
            "No face was detected in the image. "
            "Use a clear frontal photograph with the "
            "entire face visible."
        )

    print(
        f"Faces detected: "
        f"{len(result.face_landmarks)}"
    )

    face_landmarks = result.face_landmarks[0]

    print(
        f"Landmarks detected: "
        f"{len(face_landmarks)}"
    )

    # --------------------------------------------------------
    # Extract and fit facial midline
    # --------------------------------------------------------

    midline_points = get_landmark_pixels(
        face_landmarks=face_landmarks,
        indices=MIDLINE_LANDMARK_INDICES,
        image_width=image_width,
        image_height=image_height,
    )

    midline_center, midline_direction = (
        fit_face_midline(midline_points)
    )

    original_angle = calculate_midline_angle(
        midline_direction
    )

    original_fit_error = calculate_line_fit_error(
        points=midline_points,
        center=midline_center,
        direction=midline_direction,
    )

    print()
    print(
        "Original midline deviation: "
        f"{original_angle:.2f} degrees"
    )

    print(
        "Original midline fit error: "
        f"{original_fit_error:.2f} pixels"
    )

    # --------------------------------------------------------
    # Create original diagnostic image
    # --------------------------------------------------------

    original_diagnostic = image_bgr.copy()

    draw_points(
        image=original_diagnostic,
        points=midline_points,
    )

    draw_midline(
        image=original_diagnostic,
        center=midline_center,
        direction=midline_direction,
    )

    draw_vertical_reference(
        image=original_diagnostic,
        x_position=float(midline_center[0]),
    )

    draw_angle_text(
        image=original_diagnostic,
        angle=original_angle,
        fit_error=original_fit_error,
        prefix="Original",
    )

    save_image(
        output_path=OUTPUT_ORIGINAL_LANDMARKS,
        image=original_diagnostic,
    )

    # --------------------------------------------------------
    # Rotate image
    # --------------------------------------------------------

    # Important:
    #
    # calculate_midline_angle() measures the deviation from
    # vertical. The inverse angle is required to correct it.
    correction_angle = -original_angle

    print(
        "Applied image correction: "
        f"{correction_angle:.2f} degrees"
    )

    rotated_image, rotation_matrix = (
        rotate_image_without_cropping(
            image=image_bgr,
            correction_angle_degrees=correction_angle,
            center=(
                float(midline_center[0]),
                float(midline_center[1]),
            ),
        )
    )

    # Transform the original landmark locations into
    # coordinates in the rotated image.
    rotated_midline_points = transform_points(
        points=midline_points,
        affine_matrix=rotation_matrix,
    )

    # Refit the transformed points to validate alignment.
    rotated_center, rotated_direction = (
        fit_face_midline(
            rotated_midline_points
        )
    )

    residual_angle = calculate_midline_angle(
        rotated_direction
    )

    rotated_fit_error = calculate_line_fit_error(
        points=rotated_midline_points,
        center=rotated_center,
        direction=rotated_direction,
    )

    # --------------------------------------------------------
    # Draw aligned result
    # --------------------------------------------------------

    aligned_diagnostic = rotated_image.copy()

    draw_points(
        image=aligned_diagnostic,
        points=rotated_midline_points,
    )

    draw_midline(
        image=aligned_diagnostic,
        center=rotated_center,
        direction=rotated_direction,
    )

    draw_vertical_reference(
        image=aligned_diagnostic,
        x_position=float(rotated_center[0]),
    )

    draw_angle_text(
        image=aligned_diagnostic,
        angle=residual_angle,
        fit_error=rotated_fit_error,
        prefix="Residual",
    )

    save_image(
        output_path=OUTPUT_ALIGNED_IMAGE,
        image=aligned_diagnostic,
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("PROCESSING COMPLETE")
    print("=" * 60)

    print(
        "Original midline deviation: "
        f"{original_angle:.2f} degrees"
    )

    print(
        "Applied correction: "
        f"{correction_angle:.2f} degrees"
    )

    print(
        "Residual deviation: "
        f"{residual_angle:.4f} degrees"
    )

    print(
        "Original diagnostic image:\n"
        f"{OUTPUT_ORIGINAL_LANDMARKS.resolve()}"
    )

    print(
        "Aligned image:\n"
        f"{OUTPUT_ALIGNED_IMAGE.resolve()}"
    )


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    try:
        main()

    except (
        FileNotFoundError,
        RuntimeError,
        ValueError,
        IndexError,
        cv2.error,
    ) as error:
        print()
        print("=" * 60)
        print("ERROR")
        print("=" * 60)
        print(
            f"{type(error).__name__}: {error}"
        )
        print()
        traceback.print_exc()

    except Exception as error:
        print()
        print("=" * 60)
        print("UNEXPECTED ERROR")
        print("=" * 60)
        print(
            f"{type(error).__name__}: {error}"
        )
        print()
        traceback.print_exc()
