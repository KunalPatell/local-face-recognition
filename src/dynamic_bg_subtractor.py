import cv2
import numpy as np

class DynamicBackgroundSubtractorMOG2:
    """Wrapper around OpenCV MOG2 Background Subtractor for a specific desk/table region."""

    def __init__(self, initial_roi: np.ndarray) -> None:
        # history=500, varThreshold=128, detectShadows=False
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=128, detectShadows=False)
        self.kernel = np.ones((5, 5), np.uint8)
        self.apply(initial_roi)

    def preprocess(self, roi: np.ndarray) -> np.ndarray:
        """Preprocesses the ROI crop to reduce high-frequency noise."""
        if len(roi.shape) == 3:
            roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        else:
            roi_gray = roi.copy()
        # Smooth image using Gaussian blur
        return cv2.GaussianBlur(roi_gray, (11, 11), 0)

    def apply(self, roi: np.ndarray) -> np.ndarray:
        """Apply background subtractor and update background model."""
        preprocessed = self.preprocess(roi)
        return self.bg_subtractor.apply(preprocessed)

    def get_foreground(self, roi: np.ndarray) -> np.ndarray:
        """Apply background subtractor with learningRate=0 to read current foreground without modifying background."""
        preprocessed = self.preprocess(roi)
        return self.bg_subtractor.apply(preprocessed, learningRate=0)

    def get_leftover_object_mask(self, foreground: np.ndarray, area_threshold: float) -> np.ndarray:
        """Find foreground mask using connected components analysis, filtering components smaller than threshold."""
        # Morphological CLOSE: dilate then erode to fill small holes inside foreground shapes
        processed = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, self.kernel)
        
        # Connect components analysis
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(processed, connectivity=4)
        
        # Find components with area exceeding our threshold (ignoring the background index 0)
        matching_labels = (stats[:, cv2.CC_STAT_AREA] > area_threshold).nonzero()[0]
        
        mask = np.zeros(labels.shape, dtype=np.uint8)
        for label in matching_labels:
            if label == 0:
                continue
            mask[labels == label] = 255
            
        return mask
