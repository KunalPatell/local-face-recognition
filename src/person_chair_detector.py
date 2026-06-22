"""YOLOv8 person + chair detector wrapper.

Loads an ``ultralytics`` model lazily and exposes a single ``detect()`` call
returning person and chair bounding boxes. If ``ultralytics`` is not installed
or the weights fail to load, construction raises and the caller is expected to
disable chair monitoring gracefully (see src.chair_monitor.ChairMonitor).

Set DEBUG_DETECTIONS = True to log every raw YOLO detection to stdout so
you can verify confidence scores and class labels at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np
import torch
from torchvision.ops import nms as tv_nms

try:
    from config import (
        TILED_DETECTION,
        MIN_CHAIR_WIDTH,
        MIN_CHAIR_HEIGHT,
        MIN_PERSON_WIDTH,
        MIN_PERSON_HEIGHT,
        YOLO_IMGSZ,
        MIN_CHAIR_ASPECT_RATIO,
        MAX_CHAIR_ASPECT_RATIO,
    )
except ImportError:
    TILED_DETECTION = False
    MIN_CHAIR_WIDTH = 35
    MIN_CHAIR_HEIGHT = 45
    MIN_PERSON_WIDTH = 30
    MIN_PERSON_HEIGHT = 40
    YOLO_IMGSZ = 640
    MIN_CHAIR_ASPECT_RATIO = 0.38
    MAX_CHAIR_ASPECT_RATIO = 1.30

DEBUG_DETECTIONS = False  # set True to log every YOLO detection to stdout

# Tiled chair detection: split the frame into overlapping tiles and run YOLO on
# each, then merge with global NMS. Measured 16 chairs vs 10 full-frame on the
# office camera — recovers small/occluded/back-row chairs. Persons are NOT tiled
# (a person would be split across tiles); only chairs use this pass.
TILE_ROWS, TILE_COLS, TILE_OVERLAP = 2, 2, 0.25
# YOLO_IMGSZ = 640 (now imported dynamically from config.py)
MIN_CHAIR_PX = 25   # filter detections smaller than this in both dimensions (noise)


@dataclass
class Detection:
    """One YOLO detection in pixel coordinates, with optional segmentation polygon."""

    bbox: list[int]          # [x1, y1, x2, y2]
    conf: float
    class_id: int
    label: str
    polygon: list[list[int]] | None = None


class PersonChairDetector:
    """Detect persons and chairs in a BGR frame with a YOLOv8 model."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        person_class_ids: Iterable[int] = (0,),
        chair_class_ids: Iterable[int] = (56,),
        person_conf: float = 0.35,
        chair_conf: float = 0.30,
    ) -> None:
        self.person_class_ids = set(int(c) for c in person_class_ids)
        self.chair_class_ids = set(int(c) for c in chair_class_ids)
        self.person_conf = float(person_conf)
        self.chair_conf = float(chair_conf)
        self.use_openvino_native = False
        self.use_opencv_hog = False

        # Determine if it's an OpenVINO model
        is_openvino_path = False
        xml_path = ""
        if model_path.lower().endswith(".xml"):
            is_openvino_path = True
            xml_path = model_path
        elif model_path.lower().endswith("_openvino_model"):
            is_openvino_path = True
            import os
            model_dir_name = os.path.basename(model_path.rstrip("/\\"))
            base_model_name = model_dir_name.replace("_openvino_model", "")
            xml_path = os.path.join(model_path, f"{base_model_name}.xml")
            if not os.path.exists(xml_path):
                # Search for any .xml file inside the folder
                for f in os.listdir(model_path):
                    if f.endswith(".xml"):
                        xml_path = os.path.join(model_path, f)
                        break

        if is_openvino_path:
            try:
                import openvino as ov
                print(f"[PersonChairDetector] Loading native OpenVINO model from '{xml_path}'...", flush=True)
                self.core = ov.Core()
                self.core.set_property({"CACHE_DIR": "logs/ov_cache"})
                self.ov_model = self.core.read_model(model=xml_path)

                # Fetch threads limit from config
                try:
                    from config import MAX_INFERENCE_THREADS
                    threads_str = str(MAX_INFERENCE_THREADS)
                except ImportError:
                    threads_str = "4"

                self.compiled_model = self.core.compile_model(
                    self.ov_model,
                    device_name="CPU",
                    config={
                        "PERFORMANCE_HINT": "LATENCY",
                        "INFERENCE_PRECISION_HINT": "f32",
                        "INFERENCE_NUM_THREADS": threads_str
                    }
                )
                self.use_openvino_native = True
                self.names = {0: "person", 56: "chair"}
                self._scan_conf = min(self.person_conf, self.chair_conf)
                print(f"[PersonChairDetector] Native OpenVINO model compiled (threads={threads_str}).", flush=True)
            except Exception as e:
                print(f"[PersonChairDetector] Failed to load native OpenVINO model: {e}. Falling back to Ultralytics/OpenCV.", flush=True)

        if not self.use_openvino_native:
            if model_path.lower() == "opencv":
                self.use_opencv_hog = True
            else:
                try:
                    from ultralytics import YOLO
                    self.model = YOLO(model_path)
                    self.names = dict(self.model.names)
                    self._scan_conf = min(self.person_conf, self.chair_conf)
                    self._wanted_classes = sorted(list(self.person_class_ids.union(self.chair_class_ids)))
                except Exception as e:
                    print(f"[PersonChairDetector] Warning: Failed to load YOLO model '{model_path}' ({e}). Falling back to OpenCV HOG detector.", flush=True)
                    self.use_opencv_hog = True

        if self.use_opencv_hog:
            self.hog = cv2.HOGDescriptor()
            self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            self.names = {0: "person", 56: "chair"}
            self.person_class_ids = {0}
            self.chair_class_ids = {56}
            self.person_conf = 0.0
            self.chair_conf = 0.0

        print(
            f"[PersonChairDetector] model={model_path} (Native OpenVINO={self.use_openvino_native}, OpenCV HOG={self.use_opencv_hog}) "
            f"person_ids={self.person_class_ids} "
            f"chair_ids={self.chair_class_ids} "
            f"person_conf={self.person_conf} chair_conf={self.chair_conf} "
            f"debug={DEBUG_DETECTIONS}",
            flush=True,
        )
        self.nested_threshold = 0.40

    def _letterbox(self, img: np.ndarray, new_shape: tuple[int, int] = (640, 640), color: tuple[int, int, int] = (114, 114, 114)):
        shape = img.shape[:2]
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
        dw /= 2
        dh /= 2
        if shape[::-1] != new_unpad:
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
        return img, r, (dw, dh)

    def detect(self, frame: np.ndarray, run_tiled: bool = True) -> tuple[list[Detection], list[Detection]]:
        """Return ``(persons, chairs)`` detected in one BGR frame."""
        if self.use_opencv_hog:
            height, width = frame.shape[:2]
            # Run OpenCV HOG pedestrian detector
            rects, weights = self.hog.detectMultiScale(
                frame,
                winStride=(8, 8),
                padding=(8, 8),
                scale=1.05
            )
            
            persons: list[Detection] = []
            chairs: list[Detection] = []
            
            for (x, y, w, h), weight in zip(rects, weights):
                x1, y1, x2, y2 = x, y, x + w, y + h
                bbox = _clip_bbox((x1, y1, x2, y2), width, height)
                w_px = bbox[2] - bbox[0]
                h_px = bbox[3] - bbox[1]
                if w_px >= MIN_PERSON_WIDTH and h_px >= MIN_PERSON_HEIGHT:
                    det = Detection(
                        bbox=bbox,
                        conf=float(weight),
                        class_id=0,
                        label="person",
                        polygon=None
                    )
                    persons.append(det)
            
            persons = _filter_nested_boxes(persons)
            return persons, chairs

        if self.use_openvino_native:
            # Native OpenVINO Inference block
            orig_h, orig_w = frame.shape[:2]
            
            # Letterbox resize
            img, ratio, (dw, dh) = self._letterbox(frame, (640, 640))
            
            # Preprocess BGR -> RGB and HWC -> CHW
            img = img[:, :, ::-1].transpose(2, 0, 1)
            img = np.ascontiguousarray(img)
            img = img.astype(np.float32) / 255.0
            img = np.expand_dims(img, axis=0)
            
            # Inference
            results = self.compiled_model([img])
            preds = results[self.compiled_model.output(0)][0]  # shape: (116, 8400)
            protos = results[self.compiled_model.output(1)][0].reshape(32, -1) # shape: (32, 25600)
            
            preds = preds.transpose(1, 0) # shape: (8400, 116)
            
            boxes = []
            scores = []
            class_ids = []
            coeffs = []

            scan_thresh = self._scan_conf
            for row in preds:
                box_coords = row[0:4]
                p_conf = row[4]
                c_conf = row[60]
                
                max_conf = max(p_conf, c_conf)
                if max_conf < scan_thresh:
                    continue
                    
                cid = 0 if p_conf >= c_conf else 56
                conf = p_conf if cid == 0 else c_conf
                
                cx, cy, w_box, h_box = box_coords
                x = cx - w_box / 2
                y = cy - h_box / 2
                
                boxes.append([float(x), float(y), float(w_box), float(h_box)])
                scores.append(float(conf))
                class_ids.append(cid)
                coeffs.append(row[84:116])

            person_indices = []
            chair_indices = []
            
            p_box_list, p_score_list, p_orig_idx = [], [], []
            c_box_list, c_score_list, c_orig_idx = [], [], []
            
            for idx, cid in enumerate(class_ids):
                if cid == 0:
                    p_box_list.append(boxes[idx])
                    p_score_list.append(scores[idx])
                    p_orig_idx.append(idx)
                elif cid == 56:
                    c_box_list.append(boxes[idx])
                    c_score_list.append(scores[idx])
                    c_orig_idx.append(idx)

            if p_box_list:
                p_nms = cv2.dnn.NMSBoxes(p_box_list, p_score_list, self.person_conf, 0.45)
                if len(p_nms) > 0:
                    person_indices = [p_orig_idx[i] for i in p_nms.flatten()]

            if c_box_list:
                c_nms = cv2.dnn.NMSBoxes(c_box_list, c_score_list, self.chair_conf, 0.25)
                if len(c_nms) > 0:
                    chair_indices = [c_orig_idx[i] for i in c_nms.flatten()]

            persons: list[Detection] = []
            chairs: list[Detection] = []

            def decode_polygon(idx):
                coeff = coeffs[idx]
                mask = np.dot(coeff, protos).reshape(160, 160)
                mask = 1.0 / (1.0 + np.exp(-mask))
                
                # Resize directly to 640x640 first for high-resolution cropping
                mask_640 = cv2.resize(mask, (640, 640), interpolation=cv2.INTER_LINEAR)
                
                # Crop to bbox in 640x640 space (pixel-accurate alignment)
                x, y, w_box, h_box = boxes[idx]
                x1, y1 = int(round(x)), int(round(y))
                x2, y2 = int(round(x + w_box)), int(round(y + h_box))
                
                mask_cropped = np.zeros_like(mask_640)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(640, x2), min(640, y2)
                mask_cropped[y1:y2, x1:x2] = mask_640[y1:y2, x1:x2]
                
                pad_y = int(dh)
                pad_x = int(dw)
                mask_unpadded = mask_cropped[pad_y:640-pad_y, pad_x:640-pad_x]
                
                mask_final = cv2.resize(mask_unpadded, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
                
                binary_mask = (mask_final >= 0.5).astype(np.uint8) * 255
                
                contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    largest = max(contours, key=cv2.contourArea)
                    if cv2.contourArea(largest) > 50:
                        return largest.reshape(-1, 2).tolist()
                return None

            for idx in person_indices:
                x, y, w_box, h_box = boxes[idx]
                pad_x, pad_y = dw, dh
                rx1 = int(round((x - pad_x) / ratio))
                ry1 = int(round((y - pad_y) / ratio))
                rx2 = int(round((x + w_box - pad_x) / ratio))
                ry2 = int(round((y + h_box - pad_y) / ratio))
                
                bbox = _clip_bbox((rx1, ry1, rx2, ry2), orig_w, orig_h)
                w_px = bbox[2] - bbox[0]
                h_px = bbox[3] - bbox[1]
                
                if w_px >= MIN_PERSON_WIDTH and h_px >= MIN_PERSON_HEIGHT:
                    poly = decode_polygon(idx)
                    persons.append(Detection(
                        bbox=bbox,
                        conf=scores[idx],
                        class_id=0,
                        label="person",
                        polygon=poly
                    ))

            for idx in chair_indices:
                x, y, w_box, h_box = boxes[idx]
                pad_x, pad_y = dw, dh
                rx1 = int(round((x - pad_x) / ratio))
                ry1 = int(round((y - pad_y) / ratio))
                rx2 = int(round((x + w_box - pad_x) / ratio))
                ry2 = int(round((y + h_box - pad_y) / ratio))
                
                bbox = _clip_bbox((rx1, ry1, rx2, ry2), orig_w, orig_h)
                w_px = bbox[2] - bbox[0]
                h_px = bbox[3] - bbox[1]
                
                # Aspect ratio filter: reject PC towers/trash bins (tall & narrow) and wide table tops/monitors (wide)
                aspect = w_px / max(1, h_px)
                if w_px >= MIN_CHAIR_WIDTH and h_px >= MIN_CHAIR_HEIGHT and MIN_CHAIR_ASPECT_RATIO <= aspect <= MAX_CHAIR_ASPECT_RATIO:
                    poly = decode_polygon(idx)
                    chairs.append(Detection(
                        bbox=bbox,
                        conf=scores[idx],
                        class_id=56,
                        label="chair",
                        polygon=poly
                    ))

            if TILED_DETECTION and run_tiled:
                chairs = self._augment_chairs_with_tiles(frame, chairs)

            chairs = _filter_nested_boxes(chairs, threshold=self.nested_threshold)
            persons = _filter_nested_boxes(persons, threshold=0.40)

            return persons, chairs

        results = self.model.predict(
            frame,
            conf=self._scan_conf,
            classes=self._wanted_classes,
            imgsz=YOLO_IMGSZ,
            verbose=False,
        )

        persons: list[Detection] = []
        chairs: list[Detection] = []
        if not results:
            return persons, chairs

        boxes = results[0].boxes
        masks = results[0].masks
        if boxes is None or boxes.xyxy is None:
            return persons, chairs

        height, width = frame.shape[:2]
        xyxy      = boxes.xyxy.cpu().numpy()
        confs     = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)
        polys_xy  = masks.xy if masks is not None else None

        if DEBUG_DETECTIONS:
            # Log every raw detection so we can see what YOLO actually finds.
            raw_items = [
                f"{self.names.get(int(cid), cid)}({int(cid)}) {float(cf):.2f}"
                for _, cf, cid in zip(xyxy, confs, class_ids)
            ]
            print(
                f"[YOLO raw] {len(raw_items)} detections: "
                + (" | ".join(raw_items) if raw_items else "none"),
                flush=True,
            )

        # ----------------------------------------------------------------
        # Per-class NMS: collapse duplicates before applying conf thresholds.
        # Without this, the 51 ghost "person" boxes flood the occupancy logic.
        # ----------------------------------------------------------------
        kept_xyxy      = []
        kept_confs     = []
        kept_class_ids = []
        kept_polys     = []

        all_classes = set(class_ids.tolist())
        for cid in all_classes:
            mask   = class_ids == cid
            c_xyxy = xyxy[mask]
            c_conf = confs[mask]
            orig_indices = np.where(mask)[0]

            # NMS: collapse overlapping boxes for this class.
            boxes_t  = torch.tensor(c_xyxy, dtype=torch.float32)
            scores_t = torch.tensor(c_conf, dtype=torch.float32)
            keep_idx = tv_nms(boxes_t, scores_t, iou_threshold=0.25)
            keep_idx = keep_idx.numpy()

            for i in keep_idx:
                kept_xyxy.append(c_xyxy[i])
                kept_confs.append(float(c_conf[i]))
                kept_class_ids.append(int(cid))
                orig_idx = orig_indices[i]
                poly = polys_xy[orig_idx] if polys_xy is not None and orig_idx < len(polys_xy) else None
                kept_polys.append(poly)

        if DEBUG_DETECTIONS:
            print(
                f"[YOLO after-NMS] {len(kept_xyxy)} detections "
                f"(was {len(xyxy)} before NMS)",
                flush=True,
            )

        for (x1, y1, x2, y2), conf, class_id, poly in zip(kept_xyxy, kept_confs, kept_class_ids, kept_polys):
            bbox = _clip_bbox((x1, y1, x2, y2), width, height)
            label = self.names.get(int(class_id), str(class_id))
            
            poly_list = None
            if poly is not None and len(poly) >= 3:
                poly_list = [[int(round(pt[0])), int(round(pt[1]))] for pt in poly]
                
            det = Detection(bbox=bbox, conf=float(conf), class_id=int(class_id), label=label, polygon=poly_list)
            w_px = bbox[2] - bbox[0]
            h_px = bbox[3] - bbox[1]

            if class_id in self.person_class_ids and conf >= self.person_conf:
                if w_px >= MIN_PERSON_WIDTH and h_px >= MIN_PERSON_HEIGHT:
                    persons.append(det)
                    if DEBUG_DETECTIONS:
                        print(f"  → PERSON  conf={conf:.3f} bbox={bbox}", flush=True)
            elif class_id in self.chair_class_ids and conf >= self.chair_conf:
                w_px = bbox[2] - bbox[0]
                h_px = bbox[3] - bbox[1]
                aspect = w_px / max(1, h_px)
                if w_px >= MIN_CHAIR_WIDTH and h_px >= MIN_CHAIR_HEIGHT and MIN_CHAIR_ASPECT_RATIO <= aspect <= MAX_CHAIR_ASPECT_RATIO:
                    chairs.append(det)
                    if DEBUG_DETECTIONS:
                        print(f"  -> CHAIR   conf={conf:.3f} bbox={bbox} aspect={aspect:.2f}", flush=True)
            elif DEBUG_DETECTIONS and conf >= self.chair_conf:
                # Show near-misses: detections that almost qualify.
                in_person = class_id in self.person_class_ids
                in_chair = class_id in self.chair_class_ids
                if in_person or in_chair:
                    kind = "person" if in_person else "chair"
                    thresh = self.person_conf if in_person else self.chair_conf
                    print(
                        f"  ✗ {kind.upper()} below threshold "
                        f"conf={conf:.3f} < {thresh:.3f} bbox={bbox} label={label}",
                        flush=True,
                    )

        if TILED_DETECTION and run_tiled:
            chairs = self._augment_chairs_with_tiles(frame, chairs)

        chairs = _filter_nested_boxes(chairs, threshold=self.nested_threshold)
        persons = _filter_nested_boxes(persons, threshold=0.40)

        if DEBUG_DETECTIONS:
            print(
                f"  → kept: {len(persons)} person(s), {len(chairs)} chair(s)",
                flush=True,
            )

        return persons, chairs

    def _augment_chairs_with_tiles(
        self, frame: np.ndarray, base_chairs: list[Detection]
    ) -> list[Detection]:
        """Add chair detections from overlapping tiles, merged with global NMS."""
        height, width = frame.shape[:2]
        chair_ids = sorted(self.chair_class_ids)
        first_chair_id = chair_ids[0] if chair_ids else 56

        # Start from the full-frame chairs, then add per-tile candidates.
        cand: list[tuple[float, float, float, float, float]] = [
            (c.bbox[0], c.bbox[1], c.bbox[2], c.bbox[3], c.conf) for c in base_chairs
        ]

        th, tw = height // TILE_ROWS, width // TILE_COLS
        oy, ox = int(th * TILE_OVERLAP), int(tw * TILE_OVERLAP)
        for r in range(TILE_ROWS):
            for c in range(TILE_COLS):
                y1 = max(0, r * th - oy); y2 = min(height, (r + 1) * th + oy)
                x1 = max(0, c * tw - ox); x2 = min(width, (c + 1) * tw + ox)
                tile = frame[y1:y2, x1:x2]
                
                # Use self.detect uniformly so tiles support OpenVINO/HOG as well
                _, tile_chairs = self.detect(tile, run_tiled=False)
                for tc in tile_chairs:
                    cand.append((tc.bbox[0] + x1, tc.bbox[1] + y1, tc.bbox[2] + x1, tc.bbox[3] + y1, tc.conf))

        if not cand:
            return base_chairs

        # Run NMS on all candidates. We can use cv2.dnn.NMSBoxes.
        boxes_nms = [[c[0], c[1], c[2]-c[0], c[3]-c[1]] for c in cand]
        scores_nms = [c[4] for c in cand]
        keep = cv2.dnn.NMSBoxes(boxes_nms, scores_nms, self.chair_conf, 0.30)
        if len(keep) == 0:
            return []

        merged: list[Detection] = []
        for i in keep.flatten():
            bx1, by1, bx2, by2, cf = cand[i]
            bbox = _clip_bbox((bx1, by1, bx2, by2), width, height)
            if (bbox[2] - bbox[0]) < MIN_CHAIR_PX or (bbox[3] - bbox[1]) < MIN_CHAIR_PX:
                continue
            merged.append(
                Detection(
                    bbox=bbox,
                    conf=float(cf),
                    class_id=first_chair_id,
                    label="chair",
                )
            )
        return merged


def _clip_bbox(bbox: tuple[float, float, float, float], width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = (int(round(v)) for v in bbox)
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width - 1))
    y2 = max(0, min(y2, height - 1))
    return [x1, y1, x2, y2]


def _filter_nested_boxes(detections: list[Detection], threshold: float = 0.40) -> list[Detection]:
    """Filter out duplicate detections of the same physical object."""
    detections = sorted(detections, key=lambda d: d.conf, reverse=True)
    kept: list[Detection] = []
    for d in detections:
        is_duplicate = False
        dw = d.bbox[2] - d.bbox[0]
        dh = d.bbox[3] - d.bbox[1]
        dcx = (d.bbox[0] + d.bbox[2]) / 2.0
        dcy = (d.bbox[1] + d.bbox[3]) / 2.0
        diag = (dw**2 + dh**2)**0.5

        for k in kept:
            kw = k.bbox[2] - k.bbox[0]
            kh = k.bbox[3] - k.bbox[1]
            kcx = (k.bbox[0] + k.bbox[2]) / 2.0
            kcy = (k.bbox[1] + k.bbox[3]) / 2.0
            kdiag = (kw**2 + kh**2)**0.5

            dist = ((dcx - kcx)**2 + (dcy - kcy)**2)**0.5
            max_diag = max(diag, kdiag)

            ix1 = max(d.bbox[0], k.bbox[0])
            iy1 = max(d.bbox[1], k.bbox[1])
            ix2 = min(d.bbox[2], k.bbox[2])
            iy2 = min(d.bbox[3], k.bbox[3])
            
            inter_val = 0.0
            if ix1 < ix2 and iy1 < iy2:
                inter_val = (ix2 - ix1) * (iy2 - iy1)
            
            d_area = dw * dh
            k_area = kw * kh
            contain_d = inter_val / float(d_area) if d_area > 0 else 0.0
            contain_k = inter_val / float(k_area) if k_area > 0 else 0.0

            union_val = d_area + k_area - inter_val
            iou_val = inter_val / float(union_val) if union_val > 0 else 0.0

            # If centers are very close, or if IoU is high, or if one box is heavily contained in another
            if dist <= 0.22 * max_diag or iou_val >= 0.25 or contain_d >= threshold or contain_k >= threshold:
                is_duplicate = True
                break

        if not is_duplicate:
            kept.append(d)
    return kept

