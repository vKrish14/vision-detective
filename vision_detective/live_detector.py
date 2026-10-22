"""YOLO26 live object detection state for the Streamlit WebRTC demo."""
from __future__ import annotations

import threading
import time

import av

_YOLO_INFERENCE_LOCK = threading.Lock()


class LiveObjectHunt:
    """Run YOLO26 on incoming frames and keep small, thread-safe game stats."""

    def __init__(self, model, target: str, confidence: float = 0.35):
        self.model = model
        self.target = target
        self.confidence = confidence
        self._lock = threading.Lock()
        self._snapshot = {
            "fps": 0.0, "objects": 0, "classes": {}, "target_seen": False,
            "score": 0, "last_inference_ms": 0.0, "last_frame_at": None,
            "error": None,
        }

    def process_frame(self, frame: av.VideoFrame) -> av.VideoFrame:
        import cv2

        image = frame.to_ndarray(format="bgr24")
        started = time.perf_counter()
        received_at = time.time()
        try:
            # YOLO models are shared by the app cache; serialize access across sessions.
            with _YOLO_INFERENCE_LOCK:
                result = self.model.predict(
                    source=image, imgsz=480, conf=self.confidence,
                    device="cpu", verbose=False,
                )[0]
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            with self._lock:
                self._snapshot["error"] = message
            cv2.rectangle(image, (0, 0), (image.shape[1], 48), (30, 30, 190), -1)
            cv2.putText(image, "DETECTOR ERROR - see details below", (12, 31),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
            return av.VideoFrame.from_ndarray(image, format="bgr24")
        elapsed = time.perf_counter() - started
        annotated = result.plot()
        names = result.names
        counts: dict[str, int] = {}
        objects = 0
        target_detected = False
        if result.boxes is not None:
            for class_id in result.boxes.cls.tolist():
                label = str(names[int(class_id)])
                counts[label] = counts.get(label, 0) + 1
                objects += 1
                target_detected |= label == self.target

        with self._lock:
            first_capture = target_detected and not self._snapshot["target_seen"]
            self._snapshot.update({
                "fps": 1.0 / elapsed if elapsed > 0 else 0.0,
                "objects": objects,
                "classes": counts,
                "target_seen": self._snapshot["target_seen"] or target_detected,
                "score": self._snapshot["score"] + (100 if first_capture else 0),
                "last_inference_ms": elapsed * 1000,
                "last_frame_at": received_at,
                "error": None,
            })
            score = self._snapshot["score"]
            captured = self._snapshot["target_seen"]

        banner = "TARGET CAPTURED +100 XP" if captured else f"LIVE OBJECT HUNT  |  FIND: {self.target.upper()}"
        cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 36), (20, 29, 31), -1)
        cv2.putText(annotated, banner, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                    (116, 215, 242) if captured else (108, 189, 231), 2, cv2.LINE_AA)
        cv2.putText(annotated, f"XP {score}  |  {1.0 / elapsed:.1f} FPS" if elapsed else f"XP {score}",
                    (12, annotated.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (240, 234, 217), 2, cv2.LINE_AA)
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    def snapshot(self) -> dict:
        with self._lock:
            return {
                **self._snapshot,
                "classes": dict(self._snapshot["classes"]),
            }
