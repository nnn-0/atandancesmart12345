// Face Recognition JavaScript

class FaceRecognition {
    constructor() {
        this.video = null;
        this.canvas = null;
        this.stream = null;
        this.capturedImage = null;
        this.isCapturing = false;
    }

    async initCamera(videoElementId) {
        try {
            this.video = document.getElementById(videoElementId);
            
            // Request camera access
            this.stream = await navigator.mediaDevices.getUserMedia({
                video: {
                    width: { ideal: 640 },
                    height: { ideal: 480 },
                    facingMode: 'user'
                }
            });
            
            this.video.srcObject = this.stream;
            return true;
        } catch (error) {
            console.error('Camera initialization failed:', error);
            this.showStatus('Camera access denied or not available', 'error');
            return false;
        }
    }

    captureImage() {
        if (!this.video || this.isCapturing) return null;
        
        this.isCapturing = true;
        
        // Create canvas to capture frame
        if (!this.canvas) {
            this.canvas = document.createElement('canvas');
        }
        
        const context = this.canvas.getContext('2d');
        this.canvas.width = this.video.videoWidth;
        this.canvas.height = this.video.videoHeight;
        
        // Draw current video frame to canvas
        context.drawImage(this.video, 0, 0);
        
        // Get image data as base64
        this.capturedImage = this.canvas.toDataURL('image/jpeg', 0.8);
        
        this.isCapturing = false;
        return this.capturedImage;
    }

    stopCamera() {
        if (this.stream) {
            this.stream.getTracks().forEach(track => track.stop());
            this.stream = null;
        }
        if (this.video) {
            this.video.srcObject = null;
        }
    }

    showStatus(message, type = 'info') {
        const statusEl = document.getElementById('face-status');
        if (statusEl) {
            statusEl.textContent = message;
            statusEl.className = `face-status ${type}`;
            statusEl.style.display = 'block';
        }
    }

    showProgress(show = true) {
        const progressEl = document.getElementById('face-recognition-progress');
        if (progressEl) {
            progressEl.style.display = show ? 'block' : 'none';
        }
    }

    async uploadFace(imageData, endpoint, additionalData = {}) {
        try {
            this.showProgress(true);
            this.showStatus('Processing face image...', 'info');
            
            const formData = new FormData();
            formData.append('face_image', imageData);
            
            // Add additional data
            for (const [key, value] of Object.entries(additionalData)) {
                formData.append(key, value);
            }
            
            const response = await fetch(endpoint, {
                method: 'POST',
                body: formData
            });
            
            const result = await response.json();
            this.showProgress(false);
            
            if (result.success) {
                this.showStatus(result.message, 'success');
                return result;
            } else {
                this.showStatus(result.message, 'error');
                return null;
            }
        } catch (error) {
            this.showProgress(false);
            this.showStatus('Network error occurred', 'error');
            console.error('Upload error:', error);
            return null;
        }
    }
}

// Global face recognition instance
const faceRecognition = new FaceRecognition();

// Faculty Registration Functions
async function initFacultyRegistration() {
    const success = await faceRecognition.initCamera('camera-feed');
    if (success) {
        document.getElementById('capture-btn').disabled = false;
        faceRecognition.showStatus('Camera ready. Position your face in the frame and click capture', 'info');
    }
}

function captureFacultyPhoto() {
    const imageData = faceRecognition.captureImage();
    if (imageData) {
        // Show captured image
        const capturedImg = document.getElementById('captured-image');
        capturedImg.src = imageData;
        capturedImg.style.display = 'block';
        
        // Update UI
        document.getElementById('capture-btn').style.display = 'none';
        document.getElementById('retake-btn').style.display = 'inline-block';
        document.getElementById('register-btn').disabled = false;
        
        faceRecognition.showStatus('Photo captured successfully. You can retake or proceed with registration.', 'success');
        
        // Store captured image for form submission
        document.getElementById('face-data').value = imageData;
    }
}

function retakeFacultyPhoto() {
    // Reset UI
    document.getElementById('captured-image').style.display = 'none';
    document.getElementById('capture-btn').style.display = 'inline-block';
    document.getElementById('retake-btn').style.display = 'none';
    document.getElementById('register-btn').disabled = true;
    document.getElementById('face-data').value = '';
    
    faceRecognition.showStatus('Position your face in the frame and click capture', 'info');
}

// Face Login Functions
async function initFaceLogin() {
    const success = await faceRecognition.initCamera('camera-feed');
    if (success) {
        document.getElementById('face-login-btn').disabled = false;
        faceRecognition.showStatus('Camera ready. Position your face and click to login', 'info');
    }
}

async function performFaceLogin() {
    const imageData = faceRecognition.captureImage();
    if (imageData) {
        const result = await faceRecognition.uploadFace(imageData, '/face_login');
        if (result && result.success) {
            // Redirect to dashboard
            setTimeout(() => {
                window.location.href = result.redirect_url;
            }, 1500);
        }
    }
}

// Attendance Functions
async function initAttendanceCapture() {
    const success = await faceRecognition.initCamera('camera-feed');
    if (success) {
        document.getElementById('mark-attendance-btn').disabled = false;
        faceRecognition.showStatus('Camera ready. Position your face to mark attendance', 'info');
    }
}

async function markAttendanceWithFace() {
    const imageData = faceRecognition.captureImage();
    if (imageData) {
        const result = await faceRecognition.uploadFace(imageData, '/mark_attendance_face');
        if (result && result.success) {
            // Update attendance status on page
            setTimeout(() => {
                location.reload();
            }, 2000);
        }
    }
}

// Utility Functions
function checkCameraSupport() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        faceRecognition.showStatus('Camera is not supported on this device', 'error');
        return false;
    }
    return true;
}

// Initialize based on page
document.addEventListener('DOMContentLoaded', function() {
    if (!checkCameraSupport()) return;
    
    // Check which page we're on and initialize accordingly
    if (document.getElementById('faculty-registration-form')) {
        initFacultyRegistration();
    } else if (document.querySelector('.face-login-container')) {
        initFaceLogin();
    } else if (document.getElementById('attendance-container')) {
        initAttendanceCapture();
    }
});

// Cleanup on page unload
window.addEventListener('beforeunload', function() {
    faceRecognition.stopCamera();
});