                                                              
                              
                                                              
                                                         
                                                 
                                                              

import os
import logging
from pathlib import Path
from typing import Dict, Optional, Any

import numpy as np

logger = logging.getLogger(__name__)


class MatlabIntegration:
    """
    MATLAB-Python Integration Module.
    
    Features:
        - Direct MATLAB engine API calls (requires MATLAB installed)
        - .mat file read/write for data exchange
        - Image processing in MATLAB
        - Edge detection, filtering, morphological operations
        - Comparison of Python vs MATLAB results
    
    Note: MATLAB Engine API requires MATLAB to be installed.
    If not available, this module provides equivalent OpenCV operations.
    """

    def __init__(self, matlab_scripts_dir: str = "matlab/"):
        self.matlab_scripts_dir = Path(matlab_scripts_dir)
        self.matlab_scripts_dir.mkdir(parents=True, exist_ok=True)
        self.engine = None
        self.matlab_available = False

        self._try_init_matlab()
        logger.info(
            f"MatlabIntegration initialized | MATLAB available: {self.matlab_available}"
        )

                                                                      
                          
                                                                      
    def _try_init_matlab(self):
        """Try to start MATLAB engine."""
        try:
            import matlab.engine                                
            self.engine = matlab.engine.start_matlab()
            self.matlab_available = True
            logger.info("MATLAB Engine started successfully")
        except ImportError:
            logger.info("MATLAB Engine not available — using OpenCV equivalents")
        except Exception as e:
            logger.warning(f"MATLAB Engine error: {e}")

    def stop_engine(self):
        """Stop the MATLAB engine."""
        if self.engine:
            self.engine.quit()
            logger.info("MATLAB Engine stopped")

                                                                      
                                                       
                                                                      
    @staticmethod
    def save_to_mat(data: Dict, filename: str):
        """Save Python data to .mat file (MATLAB-compatible)."""
        from scipy.io import savemat
        os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
        savemat(filename, data)
        logger.info(f"Data saved to .mat: {filename}")

    @staticmethod
    def load_from_mat(filename: str) -> Dict:
        """Load data from .mat file."""
        from scipy.io import loadmat
        data = loadmat(filename, squeeze_me=True)
                                     
        data = {k: v for k, v in data.items() if not k.startswith("__")}
        logger.info(f"Data loaded from .mat: {filename} | keys: {list(data.keys())}")
        return data

                                                                      
                                                 
                                                                      
    @staticmethod
    def rgb2gray(image: np.ndarray) -> np.ndarray:
        """Convert RGB to grayscale (MATLAB-equivalent: rgb2gray)."""
        import cv2
        if image.ndim == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return image

    @staticmethod
    def imresize(image: np.ndarray, size: tuple) -> np.ndarray:
        """Resize image (MATLAB-equivalent: imresize)."""
        import cv2
        return cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def edge_detection(
        image: np.ndarray, method: str = "canny", **kwargs
    ) -> np.ndarray:
        """
        Edge detection (MATLAB-equivalent: edge).
        
        Methods: canny, sobel, laplacian, prewitt
        """
        import cv2

        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        if method == "canny":
            low = kwargs.get("low_threshold", 50)
            high = kwargs.get("high_threshold", 150)
            return cv2.Canny(gray, low, high)
        elif method == "sobel":
            ksize = kwargs.get("ksize", 3)
            sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
            sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
            return np.sqrt(sobel_x**2 + sobel_y**2).astype(np.uint8)
        elif method == "laplacian":
            return cv2.Laplacian(gray, cv2.CV_64F).astype(np.uint8)
        elif method == "prewitt":
            kernel_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
            kernel_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
            prewitt_x = cv2.filter2D(gray, cv2.CV_64F, kernel_x)
            prewitt_y = cv2.filter2D(gray, cv2.CV_64F, kernel_y)
            return np.sqrt(prewitt_x**2 + prewitt_y**2).astype(np.uint8)
        else:
            raise ValueError(f"Unknown edge method: {method}")

    @staticmethod
    def image_filter(
        image: np.ndarray, filter_type: str = "gaussian", **kwargs
    ) -> np.ndarray:
        """
        Apply image filter (MATLAB-equivalent: imgaussfilt, medfilt2, etc.)
        
        Types: gaussian, median, bilateral, average
        """
        import cv2

        if filter_type == "gaussian":
            ksize = kwargs.get("ksize", 5)
            sigma = kwargs.get("sigma", 1.0)
            return cv2.GaussianBlur(image, (ksize, ksize), sigma)
        elif filter_type == "median":
            ksize = kwargs.get("ksize", 5)
            return cv2.medianBlur(image, ksize)
        elif filter_type == "bilateral":
            d = kwargs.get("d", 9)
            sigma_color = kwargs.get("sigma_color", 75)
            sigma_space = kwargs.get("sigma_space", 75)
            return cv2.bilateralFilter(image, d, sigma_color, sigma_space)
        elif filter_type == "average":
            ksize = kwargs.get("ksize", 5)
            return cv2.blur(image, (ksize, ksize))
        else:
            raise ValueError(f"Unknown filter: {filter_type}")

    @staticmethod
    def morphological_operation(
        image: np.ndarray, operation: str = "dilate", kernel_size: int = 5
    ) -> np.ndarray:
        """
        Morphological operations (MATLAB-equivalent: imdilate, imerode, etc.)
        
        Operations: dilate, erode, open, close, gradient, tophat, blackhat
        """
        import cv2

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (kernel_size, kernel_size)
        )

        ops = {
            "dilate": cv2.MORPH_DILATE,
            "erode": cv2.MORPH_ERODE,
            "open": cv2.MORPH_OPEN,
            "close": cv2.MORPH_CLOSE,
            "gradient": cv2.MORPH_GRADIENT,
            "tophat": cv2.MORPH_TOPHAT,
            "blackhat": cv2.MORPH_BLACKHAT,
        }

        if operation not in ops:
            raise ValueError(f"Unknown operation: {operation}")

        return cv2.morphologyEx(image, ops[operation], kernel)

    @staticmethod
    def histogram_equalization(image: np.ndarray) -> np.ndarray:
        """Histogram equalization (MATLAB-equivalent: histeq)."""
        import cv2

        if image.ndim == 3:
            ycrcb = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
            ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
            return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
        return cv2.equalizeHist(image)

    @staticmethod
    def threshold(
        image: np.ndarray, method: str = "otsu"
    ) -> np.ndarray:
        """
        Image thresholding (MATLAB-equivalent: imbinarize, graythresh).
        
        Methods: otsu, adaptive_mean, adaptive_gaussian, binary
        """
        import cv2

        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        if method == "otsu":
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        elif method == "adaptive_mean":
            binary = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2
            )
        elif method == "adaptive_gaussian":
            binary = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
            )
        elif method == "binary":
            _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        else:
            raise ValueError(f"Unknown threshold method: {method}")

        return binary

    @staticmethod
    def contour_detection(image: np.ndarray) -> tuple:
        """
        Find contours in an image (MATLAB-equivalent: bwboundaries).
        
        Returns:
            contours, hierarchy
        """
        import cv2

        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        contours, hierarchy = cv2.findContours(
            binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )
        return contours, hierarchy

    @staticmethod
    def hough_lines(image: np.ndarray) -> np.ndarray:
        """Detect lines using Hough transform (MATLAB-equivalent: hough, houghlines)."""
        import cv2

        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 100, minLineLength=50, maxLineGap=10)
        return lines

    @staticmethod
    def color_space_conversion(
        image: np.ndarray, target: str = "hsv"
    ) -> np.ndarray:
        """Color space conversion (MATLAB-equivalent: rgb2hsv, rgb2lab)."""
        import cv2

        conversions = {
            "hsv": cv2.COLOR_RGB2HSV,
            "lab": cv2.COLOR_RGB2LAB,
            "ycrcb": cv2.COLOR_RGB2YCrCb,
            "gray": cv2.COLOR_RGB2GRAY,
            "luv": cv2.COLOR_RGB2LUV,
        }

        if target not in conversions:
            raise ValueError(f"Unknown color space: {target}")

        return cv2.cvtColor(image, conversions[target])

                                                                      
                                         
                                                                      
    def run_matlab_command(self, command: str) -> Any:
        """Execute a MATLAB command via the engine."""
        if not self.matlab_available:
            logger.warning("MATLAB Engine not available")
            return None
        try:
            assert self.engine is not None
            result = self.engine.eval(command, nargout=0)
            return result
        except Exception as e:
            logger.error(f"MATLAB command error: {e}")
            return None

    def run_matlab_script(self, script_name: str) -> Any:
        """Run a MATLAB .m script."""
        if not self.matlab_available:
            logger.warning("MATLAB Engine not available")
            return None
        try:
            script_path = str(self.matlab_scripts_dir / script_name)
            assert self.engine is not None
            self.engine.addpath(str(self.matlab_scripts_dir))
            result = self.engine.eval(
                script_name.replace(".m", ""), nargout=0
            )
            return result
        except Exception as e:
            logger.error(f"MATLAB script error: {e}")
            return None

    def matlab_edge_detection(self, image: np.ndarray, method: str = "canny"):
        """Run edge detection in MATLAB (if available)."""
        if not self.matlab_available:
            return self.edge_detection(image, method)

        import matlab                                
        gray = self.rgb2gray(image)
        matlab_img = matlab.double(gray.tolist())                              
        assert self.engine is not None
        result = self.engine.edge(matlab_img, method)
        return np.array(result).astype(np.uint8)

                                                                      
                              
                                                                      
    def generate_matlab_scripts(self):
        """Generate equivalent MATLAB scripts for reference."""
        scripts = {
            "edge_detection_demo.m": """
%% Edge Detection Demo - MATLAB
% Equivalent to Python OpenCV edge detection

% Read image
img = imread('data/sample.jpg');
gray = rgb2gray(img);

% Canny edge detection
edges_canny = edge(gray, 'Canny');

% Sobel edge detection
edges_sobel = edge(gray, 'Sobel');

% Prewitt edge detection
edges_prewitt = edge(gray, 'Prewitt');

% Display results
figure;
subplot(2,2,1); imshow(gray); title('Original');
subplot(2,2,2); imshow(edges_canny); title('Canny');
subplot(2,2,3); imshow(edges_sobel); title('Sobel');
subplot(2,2,4); imshow(edges_prewitt); title('Prewitt');
sgtitle('Edge Detection Comparison');
""",
            "image_processing_demo.m": """
%% Image Processing Demo - MATLAB
% Filtering, morphological operations, histogram equalization

% Read image
img = imread('data/sample.jpg');
gray = rgb2gray(img);

% Gaussian filter
filtered_gauss = imgaussfilt(gray, 2);

% Median filter  
filtered_med = medfilt2(gray, [5 5]);

% Histogram equalization
equalized = histeq(gray);

% Otsu thresholding
level = graythresh(gray);
binary = imbinarize(gray, level);

% Morphological operations
se = strel('disk', 5);
dilated = imdilate(binary, se);
eroded = imerode(binary, se);
opened = imopen(binary, se);
closed = imclose(binary, se);

% Display
figure;
subplot(2,3,1); imshow(gray); title('Original');
subplot(2,3,2); imshow(filtered_gauss); title('Gaussian');
subplot(2,3,3); imshow(equalized); title('Hist Eq');
subplot(2,3,4); imshow(binary); title('Otsu');
subplot(2,3,5); imshow(dilated); title('Dilated');
subplot(2,3,6); imshow(opened); title('Opened');
""",
            "face_detection_demo.m": """
%% Face Detection Demo - MATLAB
% Using Computer Vision Toolbox

% Read image
img = imread('data/sample_face.jpg');

% Create face detector
faceDetector = vision.CascadeObjectDetector();

% Detect faces
bboxes = step(faceDetector, img);

% Draw bounding boxes
detectedImg = insertObjectAnnotation(img, 'rectangle', bboxes, 'Face');

% Display
figure;
imshow(detectedImg);
title('Face Detection');
""",
            "object_detection_demo.m": """
%% Object Detection Demo - MATLAB
% Using pretrained YOLO v4

% Load pretrained network (requires Deep Learning Toolbox)
% net = yolov4ObjectDetector('csp-darknet53-coco');

% Read image
img = imread('data/sample.jpg');

% Detect objects
% [bboxes, scores, labels] = detect(net, img);

% For demo without toolbox - use template matching
template = imread('data/template.jpg');
gray_img = rgb2gray(img);
gray_template = rgb2gray(template);

% Normalized cross-correlation
c = normxcorr2(gray_template, gray_img);
[ypeak, xpeak] = find(c == max(c(:)));

fprintf('Template found at: (%d, %d)\\n', xpeak, ypeak);
""",
            "medical_imaging_demo.m": """
%% Medical Imaging Demo - MATLAB
% X-ray image analysis

% Read medical image
img = imread('data/medical/sample_xray.jpg');
gray = rgb2gray(img);

% Enhance contrast (CLAHE)
enhanced = adapthisteq(gray, 'ClipLimit', 0.02);

% Segment using active contours
mask = zeros(size(gray));
mask(50:end-50, 50:end-50) = 1;
segmented = activecontour(gray, mask, 300, 'Chan-Vese');

% Feature extraction
stats = regionprops(segmented, 'Area', 'Perimeter', 'Eccentricity');

% Display
figure;
subplot(1,3,1); imshow(gray); title('Original');
subplot(1,3,2); imshow(enhanced); title('Enhanced');
subplot(1,3,3); imshow(segmented); title('Segmented');
""",
        }

        for filename, content in scripts.items():
            filepath = self.matlab_scripts_dir / filename
            with open(filepath, "w") as f:
                f.write(content.strip() + "\n")
            logger.info(f"MATLAB script generated: {filepath}")

        logger.info(f"Generated {len(scripts)} MATLAB scripts in {self.matlab_scripts_dir}")
