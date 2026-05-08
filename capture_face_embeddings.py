import argparse
import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.request import urlretrieve

import cv2
import numpy as np

def _now_stamp() -> str:
    # Example: 2026-05-08T14-33-10
    return datetime.now().strftime("%Y-%m-%dT%H-%M-%S")


def _load_index(index_path: Path) -> Dict[str, Any]:
    if not index_path.exists():
        return {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "people": {},
        }

    with index_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("index.json is not a JSON object")

    data.setdefault("people", {})
    return data


def _save_index(index_path: Path, index_data: Dict[str, Any]) -> None:
    index_data["updated_at"] = datetime.now().isoformat(timespec="seconds")
    index_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = index_path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(index_data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp_path, index_path)


def _largest_face_index(face_locations: List[Tuple[int, int, int, int]]) -> int:
    # face_recognition uses (top, right, bottom, left)
    areas = []
    for (top, right, bottom, left) in face_locations:
        areas.append(max(0, right - left) * max(0, bottom - top))
    return int(np.argmax(np.asarray(areas)))


YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
SFACE_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/"
    "models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
)


def _download_if_missing(dst: Path, url: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    print(f"[i] Downloading model: {dst.name}")
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    urlretrieve(url, tmp)  # nosec - downloading public model files by URL
    os.replace(tmp, dst)


def _get_opencv_models(models_dir: Path) -> Tuple[Path, Path]:
    yunet_path = models_dir / "face_detection_yunet_2023mar.onnx"
    sface_path = models_dir / "face_recognition_sface_2021dec.onnx"
    _download_if_missing(yunet_path, YUNET_URL)
    _download_if_missing(sface_path, SFACE_URL)
    return yunet_path, sface_path


def _get_embedding_from_frame(
    frame_bgr: np.ndarray,
    *,
    detector: "cv2.FaceDetectorYN",
    recognizer: "cv2.FaceRecognizerSF",
) -> Tuple[np.ndarray, str]:
    """Returns (embedding, debug_message). Raises ValueError if no face found."""
    h, w = frame_bgr.shape[:2]
    detector.setInputSize((w, h))

    ok, faces = detector.detect(frame_bgr)
    if not ok or faces is None or len(faces) == 0:
        raise ValueError("No face detected")

    # faces: Nx15 -> [x, y, w, h, score, ...]
    boxes = []
    areas = []
    for f in faces:
        x, y, bw, bh = f[:4]
        left = int(max(0, x))
        top = int(max(0, y))
        right = int(min(w - 1, x + bw))
        bottom = int(min(h - 1, y + bh))
        boxes.append((left, top, right, bottom))
        areas.append(max(0, right - left) * max(0, bottom - top))

    chosen = int(np.argmax(np.asarray(areas)))
    left, top, right, bottom = boxes[chosen]
    face_box = np.array([left, top, right - left, bottom - top], dtype=np.int32)

    aligned = recognizer.alignCrop(frame_bgr, face_box)
    feat = recognizer.feature(aligned)
    emb = np.asarray(feat.flatten(), dtype=np.float32)
    emb_norm = emb / (np.linalg.norm(emb) + 1e-12)

    if len(faces) == 1:
        return emb_norm, "1 face detected (opencv-sface)"
    return emb_norm, f"{len(faces)} faces detected; saved largest face (opencv-sface)"


def _open_camera(camera_index: int) -> cv2.VideoCapture:
    # Try a few backends; MSMF often works better on Windows.
    backends = [
        ("DSHOW", getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY)),
        ("MSMF", getattr(cv2, "CAP_MSMF", cv2.CAP_ANY)),
        ("ANY", cv2.CAP_ANY),
    ]

    for name, backend in backends:
        cap = cv2.VideoCapture(camera_index, backend)
        if cap.isOpened():
            print(f"[i] Opened camera {camera_index} with backend {name}")
            return cap

        cap.release()

    # Final fallback: no backend specified.
    cap = cv2.VideoCapture(camera_index)
    if cap.isOpened():
        print(f"[i] Opened camera {camera_index} with default backend")
        return cap
    cap.release()
    raise RuntimeError(
        f"Could not open camera index {camera_index}. "
        "Try --probe to find a working index, or close other apps using the camera. "
        "Also check Windows Settings > Privacy & security > Camera (allow desktop apps)."
    )


def probe_cameras(*, max_index: int = 5) -> List[Dict[str, Any]]:
    """Try opening camera indices and return a list of working options.

    Each entry contains: index, backend, width, height.
    """
    backends = [
        ("DSHOW", getattr(cv2, "CAP_DSHOW", None)),
        ("MSMF", getattr(cv2, "CAP_MSMF", None)),
        ("ANY", cv2.CAP_ANY),
    ]
    results: List[Dict[str, Any]] = []

    for idx in range(max_index):
        for backend_name, backend in backends:
            if backend is None:
                continue

            cap = cv2.VideoCapture(idx, backend)
            try:
                if not cap.isOpened():
                    continue

                ok, frame = cap.read()
                if not ok or frame is None:
                    continue

                h, w = frame.shape[:2]
                results.append(
                    {"index": idx, "backend": backend_name, "width": int(w), "height": int(h)}
                )
            finally:
                cap.release()

    # Deduplicate by index, prefer DSHOW/MSMF over ANY.
    backend_rank = {"DSHOW": 0, "MSMF": 1, "ANY": 2}
    best_by_index: Dict[int, Dict[str, Any]] = {}
    for r in results:
        i = int(r["index"])
        if i not in best_by_index:
            best_by_index[i] = r
            continue
        if backend_rank.get(r["backend"], 99) < backend_rank.get(best_by_index[i]["backend"], 99):
            best_by_index[i] = r

    return [best_by_index[i] for i in sorted(best_by_index.keys())]


def capture_loop(*, name: str, camera_index: int, output_dir: Path, models_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "index.json"
    index_data = _load_index(index_path)
    people: Dict[str, List[Any]] = index_data.setdefault("people", {})
    people.setdefault(name, [])

    # Backward compatibility: older versions stored a list[str] of embedding paths.
    if people[name] and isinstance(people[name][0], str):
        people[name] = [{"embedding": p, "image": None} for p in people[name]]

    yunet_path, sface_path = _get_opencv_models(models_dir)
    detector = cv2.FaceDetectorYN.create(str(yunet_path), "", (320, 320))
    recognizer = cv2.FaceRecognizerSF.create(str(sface_path), "")

    cap = _open_camera(camera_index)

    window_title = "Face Capture (Enter=save, Q=quit)"

    capture_requested = threading.Event()
    stop_requested = threading.Event()

    def _stdin_worker() -> None:
        # Press Enter in the terminal to capture. Type 'q' then Enter to quit.
        while not stop_requested.is_set():
            try:
                text = input()
            except EOFError:
                return

            if text.strip().lower() in {"q", "quit", "exit"}:
                stop_requested.set()
                return
            capture_requested.set()

    print("Camera window is open.")
    print("- Press Enter in the camera window OR press Enter in this terminal to capture")
    print("- Press Q in the camera window OR type q + Enter here to quit")

    t = threading.Thread(target=_stdin_worker, daemon=True)
    t.start()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Failed to read from camera")

            overlay = frame.copy()
            cv2.putText(
                overlay,
                f"Name: {name}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                overlay,
                "Press Enter to capture+save embedding | Press Q to quit",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(window_title, overlay)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break

            if stop_requested.is_set():
                break

            # Enter key can come through as 13 (CR) on Windows.
            enter_pressed = key in (10, 13)
            if not enter_pressed and not capture_requested.is_set():
                continue

            capture_requested.clear()

            try:
                embedding, debug_msg = _get_embedding_from_frame(
                    frame, detector=detector, recognizer=recognizer
                )
            except ValueError as e:
                print(f"[!] {e}. Try again (ensure face is visible).")
                continue

            person_dir = output_dir / "people" / name
            person_dir.mkdir(parents=True, exist_ok=True)

            stamp = _now_stamp()
            embedding_path = person_dir / f"{stamp}.npy"
            np.save(str(embedding_path), embedding)

            image_path = person_dir / f"{stamp}.jpg"
            cv2.imwrite(str(image_path), frame)

            rel = embedding_path.relative_to(output_dir).as_posix()
            rel_img = image_path.relative_to(output_dir).as_posix()
            people[name].append({"embedding": rel, "image": rel_img, "created_at": stamp})
            _save_index(index_path, index_data)

            print(f"[+] Saved image: {rel_img}")
            print(f"[+] Saved embedding: {rel} ({debug_msg})")

    finally:
        stop_requested.set()
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Capture a face embedding from your webcam and save it under a person name. "
            "Use only with consent."
        )
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("embeddings"),
        help="Output folder (default: ./embeddings)",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Folder to store face models (default: <out>/models)",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Probe camera indices/backends and print working options, then exit",
    )

    args = parser.parse_args()

    if args.probe:
        print("Probing cameras...")
        found = probe_cameras(max_index=8)
        if not found:
            print("[!] No working camera found via OpenCV.")
            print("    - Check Windows camera permission for desktop apps")
            print("    - Close apps using camera (Zoom/Teams/Camera/Browser)")
            print("    - Confirm camera works in the built-in Windows Camera app")
        else:
            for r in found:
                print(
                    f"[+] index={r['index']} backend={r['backend']} frame={r['width']}x{r['height']}"
                )
            print("\nRun for example:")
            print(f"  python {Path(__file__).name} --camera {found[0]['index']}")
        return

    name = input("Enter person name to enroll: ").strip()
    if not name:
        raise SystemExit("Name cannot be empty")

    models_dir = args.models_dir if args.models_dir is not None else (args.out / "models")
    capture_loop(
        name=name,
        camera_index=args.camera,
        output_dir=args.out,
        models_dir=models_dir,
    )


if __name__ == "__main__":
    main()
