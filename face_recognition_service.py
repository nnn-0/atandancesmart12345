import cv2
import numpy as np
import base64
import json
import logging
from io import BytesIO
from PIL import Image
import os
from sklearn.metrics.pairwise import cosine_similarity
import threading
from concurrent.futures import ThreadPoolExecutor
import time

# Modern deep learning face recognition
try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
    logging.info("DeepFace loaded successfully - mobile-quality face recognition enabled")
except ImportError as e:
    DEEPFACE_AVAILABLE = False
    logging.warning(f"DeepFace not available: {e}. Falling back to traditional features.")

class FaceRecognitionService:
    def __init__(self):
        # Initialize mobile-quality face recognition system
        try:
            # Primary: Modern DeepFace system for mobile-quality accuracy
            self.use_deepface = DEEPFACE_AVAILABLE
            self.models_loaded = False
            
            if self.use_deepface:
                self.deepface_model = 'Facenet512'  # Mobile-quality model
                self.detector_backend = 'retinaface'  # Best detector
                logging.info(f"Mobile-quality face recognition: {self.deepface_model} with {self.detector_backend}")
                
                # Pre-load models for faster inference
                try:
                    # Warm up the model with a dummy image
                    dummy_img = np.zeros((224, 224, 3), dtype=np.uint8)
                    DeepFace.represent(dummy_img, model_name=self.deepface_model, detector_backend=self.detector_backend)
                    self.models_loaded = True
                    logging.info("DeepFace models pre-loaded successfully")
                except Exception as e:
                    logging.warning(f"DeepFace model pre-loading failed: {e}. Will load on demand.")
                    self.models_loaded = False
            
            # Fallback: Traditional OpenCV detector
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            if self.face_cascade.empty():
                raise Exception("Could not load frontal face cascade")
                
            # Enhanced caching system for 3000+ users
            self.encoding_cache = {}
            self.cache_lock = threading.Lock()
            self.max_cache_size = 3000  # Cache all encodings for maximum speed
            
            # High-performance thread pool optimized for 3000+ users
            self.executor = ThreadPoolExecutor(max_workers=16)
            
            quality_level = "MOBILE-QUALITY" if self.use_deepface else "Traditional"
            logging.info(f"Face recognition service initialized successfully - {quality_level} mode")
            
        except Exception as e:
            logging.error(f"Face recognition initialization error: {e}")
            raise

    def extract_face_from_image(self, image_data):
        """Extract mobile-quality face embedding from base64 image data"""
        try:
            # Decode base64 image
            if ',' in image_data:
                image_data = image_data.split(',')[1]
            
            image_bytes = base64.b64decode(image_data)
            image = Image.open(BytesIO(image_bytes))
            
            # Convert to RGB format for DeepFace
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            cv_image = np.array(image)
            
            # Use mobile-quality DeepFace if available
            if self.use_deepface:
                return self._extract_deepface_embedding(cv_image)
            else:
                # Fallback to traditional method
                return self._extract_traditional_features(cv_image)
            
        except Exception as e:
            logging.error(f"Face extraction error: {e}")
            return None, f"Error processing image: {str(e)}"
    
    def _extract_deepface_embedding(self, cv_image):
        """Extract mobile-quality face embedding using DeepFace (99%+ accuracy)"""
        try:
            # Use DeepFace with FaceNet for mobile-quality embeddings
            representations = DeepFace.represent(
                img_path=cv_image,
                model_name=self.deepface_model,  # Facenet512 for mobile quality
                detector_backend=self.detector_backend,  # RetinaFace for best detection
                enforce_detection=True,  # Ensure face is detected
                align=True  # Face alignment for better accuracy
            )
            
            if not representations:
                return None, "No face detected with mobile-quality detector"
            
            # Get the first (best) face embedding
            embedding = representations[0]['embedding']
            embedding = np.array(embedding, dtype=np.float32)
            
            # Normalize embedding for better comparison
            embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
            
            logging.info(f"Mobile-quality embedding extracted: {len(embedding)} dimensions")
            return embedding, "Mobile-quality face embedding extracted successfully"
            
        except Exception as e:
            logging.warning(f"DeepFace extraction failed: {e}. Falling back to traditional method.")
            # Fallback to traditional method
            return self._extract_traditional_features(cv_image)
    
    def _extract_traditional_features(self, cv_image):
        """Fallback traditional feature extraction method"""
        try:
            # Convert to grayscale for traditional processing
            if len(cv_image.shape) == 3:
                gray = cv2.cvtColor(cv_image, cv2.COLOR_RGB2GRAY)
            else:
                gray = cv_image
                
            # Face detection using traditional method
            gray = cv2.equalizeHist(gray)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(50, 50))
            
            if len(faces) == 0:
                return None, "No face detected with traditional detector"
            
            # Get largest face
            largest_face = max(faces, key=lambda face: face[2] * face[3])
            x, y, w, h = largest_face
            
            # Extract face region with padding
            padding = 20
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(gray.shape[1] - x, w + 2 * padding)
            h = min(gray.shape[0] - y, h + 2 * padding)
            
            face_roi = gray[y:y+h, x:x+w]
            face_roi = cv2.resize(face_roi, (100, 100))
            
            # Extract traditional features
            face_encoding = self._extract_advanced_features(face_roi)
            return face_encoding, "Traditional face features extracted"
            
        except Exception as e:
            logging.error(f"Traditional extraction failed: {e}")
            return None, f"Face extraction failed: {str(e)}"

    def _extract_advanced_features(self, face_image):
        """Extract mobile-quality features from face image for 3500+ users"""
        try:
            features = []
            
            # Ensure proper data type and size
            face_image = face_image.astype(np.uint8)
            face_resized = cv2.resize(face_image, (128, 128))  # Larger size for better features
            
            # 1. Local Binary Patterns (LBP) - excellent for face recognition
            def compute_lbp(image, radius=3, n_points=24):
                lbp = np.zeros_like(image)
                for i in range(radius, image.shape[0] - radius):
                    for j in range(radius, image.shape[1] - radius):
                        center = image[i, j]
                        binary_string = ""
                        for k in range(n_points):
                            angle = 2 * np.pi * k / n_points
                            x = int(i + radius * np.cos(angle))
                            y = int(j + radius * np.sin(angle))
                            if 0 <= x < image.shape[0] and 0 <= y < image.shape[1]:
                                if image[x, y] >= center:
                                    binary_string += "1"
                                else:
                                    binary_string += "0"
                        # Ensure LBP values are within uint8 range
                        if len(binary_string) == n_points:
                            lbp_val = int(binary_string, 2)
                            lbp[i, j] = min(lbp_val, 255)  # Clip to uint8 max
                        else:
                            lbp[i, j] = 0
                return lbp
            
            lbp = compute_lbp(face_resized)
            lbp_hist, _ = np.histogram(lbp.flatten(), bins=256, range=(0, 256))
            lbp_hist = lbp_hist.astype(float)
            lbp_hist /= (lbp_hist.sum() + 1e-7)  # Normalize
            features.extend(lbp_hist.tolist())
            
            # 2. Histogram of Oriented Gradients (HOG) features
            # Compute gradients
            grad_x = cv2.Sobel(face_resized, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(face_resized, cv2.CV_64F, 0, 1, ksize=3)
            
            # Calculate magnitude and angle
            magnitude = np.sqrt(grad_x**2 + grad_y**2)
            angle = np.arctan2(grad_y, grad_x) * 180 / np.pi
            angle[angle < 0] += 180  # Convert to 0-180 range
            
            # Create HOG descriptor
            cell_size = 8
            bin_size = 20
            n_bins = 180 // bin_size
            
            hog_features = []
            for i in range(0, face_resized.shape[0] - cell_size, cell_size):
                for j in range(0, face_resized.shape[1] - cell_size, cell_size):
                    cell_mag = magnitude[i:i+cell_size, j:j+cell_size]
                    cell_angle = angle[i:i+cell_size, j:j+cell_size]
                    
                    hist, _ = np.histogram(cell_angle, bins=n_bins, range=(0, 180), weights=cell_mag)
                    hist = hist.astype(float)
                    hist /= (np.linalg.norm(hist) + 1e-7)
                    hog_features.extend(hist.tolist())
            
            features.extend(hog_features)
            
            # 3. Enhanced regional analysis
            regions = [
                face_resized[0:64, 0:64],        # Top-left
                face_resized[0:64, 64:128],      # Top-right  
                face_resized[64:128, 0:64],      # Bottom-left
                face_resized[64:128, 64:128],    # Bottom-right
                face_resized[32:96, 32:96],      # Center
                face_resized[16:48, 40:88],      # Eye region
                face_resized[80:112, 40:88],     # Mouth region
            ]
            
            for region in regions:
                if region.size > 0:
                    # Statistical features - ensure proper data types and ranges
                    mean_val = float(np.clip(np.mean(region), 0, 255))
                    std_val = float(np.clip(np.std(region), 0, 127))  # Reduced range for stability
                    var_val = float(np.clip(np.var(region), 0, 16383))  # Reduced variance range
                    
                    features.extend([mean_val, std_val, var_val])
                    
                    # Histogram
                    hist, _ = np.histogram(region.flatten(), bins=32, range=(0, 256))
                    hist = hist.astype(float)
                    hist /= (hist.sum() + 1e-7)
                    features.extend(hist.tolist())
            
            # 4. Frequency domain features using DCT
            face_float = face_resized.astype(np.float32)
            dct = cv2.dct(face_float)
            dct_features = dct[:16, :16].flatten()  # Take top-left coefficients
            dct_features = np.clip(dct_features, -255, 255)  # Clip to valid range
            dct_features = (dct_features - np.mean(dct_features)) / (np.std(dct_features) + 1e-7)
            features.extend(dct_features.tolist())
            
            # Normalize features for consistent comparisons across large datasets
            features = np.array(features)
            features = (features - np.mean(features)) / (np.std(features) + 1e-7)
            return features
            
        except Exception as e:
            logging.error(f"Feature extraction error: {e}")
            # Fallback to simple features
            return self._extract_simple_features(face_image)
    
    def _extract_simple_features(self, face_image):
        """Fallback simple feature extraction"""
        try:
            features = []
            
            # Ensure proper data type
            face_image = face_image.astype(np.uint8)
            
            # 1. Raw pixel intensities (normalized)
            normalized_pixels = face_image.flatten() / 255.0
            features.extend(normalized_pixels.tolist())
            
            # 2. Histogram features
            hist = cv2.calcHist([face_image], [0], None, [256], [0, 256])
            hist_normalized = cv2.normalize(hist, hist).flatten()
            features.extend(hist_normalized.tolist())
            
            return np.array(features, dtype=np.float32)
            
        except Exception as e:
            logging.error(f"Simple feature extraction error: {e}")
            return np.zeros(1000, dtype=np.float32)  # Return default features
    
    def compare_faces(self, face_encoding1, face_encoding2):
        """Compare two face encodings using mobile-quality similarity metrics"""
        try:
            if face_encoding1 is None or face_encoding2 is None:
                return False, 0.0
            
            # Ensure both encodings are numpy arrays
            if not isinstance(face_encoding1, np.ndarray):
                face_encoding1 = np.array(face_encoding1, dtype=np.float32)
            if not isinstance(face_encoding2, np.ndarray):
                face_encoding2 = np.array(face_encoding2, dtype=np.float32)
            
            # Mobile-quality comparison for DeepFace embeddings
            if self.use_deepface and len(face_encoding1) == 512:  # FaceNet512 embeddings
                # Use Euclidean distance for DeepFace embeddings (better than cosine for normalized embeddings)
                distance = np.linalg.norm(face_encoding1 - face_encoding2)
                # Convert distance to similarity (lower distance = higher similarity)
                similarity = 1.0 / (1.0 + distance)
                
                # Mobile-quality threshold: much higher accuracy
                is_match = similarity > 0.85  # Stricter threshold for mobile quality
                confidence = float(similarity)
                
                logging.debug(f"Mobile-quality comparison: distance={distance:.4f}, similarity={similarity:.4f}")
                
            else:
                # Traditional cosine similarity for older features
                face_encoding1 = face_encoding1.reshape(1, -1)
                face_encoding2 = face_encoding2.reshape(1, -1)
                
                similarity = cosine_similarity(face_encoding1, face_encoding2)[0][0]
                confidence = float(similarity)
                
                # Traditional threshold
                is_match = confidence > 0.96
                
                logging.debug(f"Traditional comparison: cosine_similarity={confidence:.4f}")
            
            return is_match, confidence
            
        except Exception as e:
            logging.error(f"Face comparison error: {e}")
            return False, 0.0
    
    def find_best_match_parallel(self, face_encoding, candidate_encodings, user_ids, threshold=None):
        """Find best match using parallel processing for large datasets"""
        try:
            if not candidate_encodings:
                return None, 0.0, None
            
            # Adaptive threshold based on face recognition method
            if threshold is None:
                threshold = 0.85 if self.use_deepface else 0.96
            
            # For datasets up to 2500 faces, use parallel processing
            def compare_single(idx):
                try:
                    stored_encoding = candidate_encodings[idx]
                    user_id = user_ids[idx]
                    
                    # Convert stored encoding to numpy array
                    if isinstance(stored_encoding, str):
                        stored_array = json.loads(stored_encoding)
                    else:
                        stored_array = stored_encoding
                    
                    is_match, confidence = self.compare_faces(face_encoding, stored_array)
                    return idx, confidence, user_id
                except Exception as e:
                    logging.error(f"Error comparing with user ID {user_ids[idx] if idx < len(user_ids) else 'unknown'}: {e}")
                    return idx, 0.0, user_ids[idx] if idx < len(user_ids) else None
            
            # Ultra-optimized batch processing for 2000+ users
            batch_size = 100  # Larger batches for better throughput with 2000 users
            futures = []
            
            for i in range(0, len(candidate_encodings), batch_size):
                batch_end = min(i + batch_size, len(candidate_encodings))
                for idx in range(i, batch_end):
                    future = self.executor.submit(compare_single, idx)
                    futures.append(future)
            
            # SECURITY FIX: Collect ALL results first to ensure proper comparison
            all_results = []
            
            for future in futures:
                try:
                    result = future.result(timeout=10)
                    all_results.append(result)
                except Exception as e:
                    logging.error(f"Comparison timeout or error: {e}")
                    continue
            
            # Find the best and second-best matches for security validation
            valid_results = [(idx, conf, user_id) for idx, conf, user_id in all_results if conf >= threshold]
            
            if not valid_results:
                return None, 0.0, None
            
            # Sort by confidence (highest first)
            valid_results.sort(key=lambda x: x[1], reverse=True)
            
            best_match_idx, highest_confidence, best_user_id = valid_results[0]
            
            # SECURITY: Require significant gap between best and second-best match
            if len(valid_results) > 1:
                second_best_confidence = valid_results[1][1]
                confidence_gap = highest_confidence - second_best_confidence
                
                # Require minimum 10% gap for security (was 5%)
                if confidence_gap < 0.10:
                    logging.warning(f"SECURITY ALERT: Ambiguous face match rejected - Best: {highest_confidence:.3f}, Second: {second_best_confidence:.3f}, Gap: {confidence_gap:.3f}")
                    return None, highest_confidence, None
            
            # Mobile-quality security check: adaptive thresholds
            if self.use_deepface:
                # Mobile-quality threshold: higher accuracy with lower numerical threshold
                min_confidence = 0.85  # DeepFace embeddings are more accurate
            else:
                # Traditional threshold: higher numerical threshold needed
                min_confidence = 0.97
                
            if highest_confidence >= min_confidence:
                logging.info(f"Mobile-quality match found: confidence={highest_confidence:.4f}, threshold={min_confidence}")
                return best_match_idx, highest_confidence, best_user_id
            else:
                logging.warning(f"SECURITY ALERT: Face confidence {highest_confidence:.3f} below security threshold of {min_confidence}")
                return None, highest_confidence, None
            
        except Exception as e:
            logging.error(f"Parallel matching error: {e}")
            return None, 0.0, None
    
    def save_face_photo(self, image_data, username):
        """Save face photo to static directory"""
        try:
            # Create photos directory if it doesn't exist
            photos_dir = os.path.join('static', 'photos')
            os.makedirs(photos_dir, exist_ok=True)
            
            # Decode base64 image
            if ',' in image_data:
                image_data = image_data.split(',')[1]
            
            image_bytes = base64.b64decode(image_data)
            image = Image.open(BytesIO(image_bytes))
            
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Save image
            photo_path = os.path.join(photos_dir, f"{username}.jpg")
            image.save(photo_path, 'JPEG', quality=90)
            
            return photo_path, "Photo saved successfully"
            
        except Exception as e:
            logging.error(f"Photo save error: {e}")
            return None, f"Error saving photo: {str(e)}"

    def validate_face_uniqueness(self, new_face_encoding, existing_encodings, threshold=0.85, enable_validation=True):
        """Validate that a new face is unique and not already registered
        
        Args:
            threshold: Lowered from 95% to 85% to reduce false rejections for 3000+ users
            enable_validation: Set to False to completely disable uniqueness check
        """
        try:
            # Allow complete bypass of uniqueness validation
            if not enable_validation:
                logging.info("Face uniqueness validation disabled - allowing registration")
                return True, "Face uniqueness validation disabled"
                
            if not existing_encodings:
                return True, "Face is unique"
            
            highest_similarity = 0.0
            closest_match = None
            
            for i, existing_encoding in enumerate(existing_encodings):
                try:
                    if isinstance(existing_encoding, str):
                        stored_array = json.loads(existing_encoding)
                    else:
                        stored_array = existing_encoding
                    
                    is_match, confidence = self.compare_faces(new_face_encoding, stored_array)
                    
                    if confidence > highest_similarity:
                        highest_similarity = confidence
                        closest_match = i + 1
                    
                    # RELAXED: Only reject if extremely similar (85% instead of 95%)
                    if confidence > threshold:
                        logging.warning(f"Face registration rejected: {confidence:.1%} similarity to existing user {i+1}")
                        return False, f"Face too similar to existing registration #{i+1} ({confidence:.1%} match). Try different angle or lighting."
                        
                except Exception as e:
                    logging.error(f"Error comparing with encoding {i}: {e}")
                    continue
            
            # Log the closest match for analysis
            if highest_similarity > 0.5:  # Only log significant similarities
                logging.info(f"Face registration approved - closest match: {highest_similarity:.1%} (user #{closest_match})")
            
            return True, "Face is unique and approved"
            
        except Exception as e:
            logging.error(f"Face uniqueness validation error: {e}")
            # FALLBACK: Allow registration if validation fails
            return True, "Validation error - registration allowed"
    
    def log_face_recognition_attempt(self, success, username=None, confidence=0.0, candidates_checked=0):
        """Log face recognition attempts for security auditing"""
        try:
            from datetime import datetime
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            status = "SUCCESS" if success else "FAILED"
            user_info = username if username else "Unknown"
            
            logging.info(f"FACE_AUTH [{timestamp}] {status} - User: {user_info}, Confidence: {confidence:.3f}, Candidates: {candidates_checked}")
            
        except Exception as e:
            logging.error(f"Error logging face recognition attempt: {e}")

# Global instance
face_service = FaceRecognitionService()