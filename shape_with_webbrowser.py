import cv2
import numpy as np
import time
import signal
import sys
from auppbot import AUPPBot
from flask import Flask, Response, render_template_string
import threading

# Try to import TensorFlow Lite
try:
   import tflite_runtime.interpreter as tflite
except ImportError:
   import tensorflow.lite as tflite

# Configuration
MODEL_PATH = "shape_model_float16.tflite"
CONFIDENCE_THRESHOLD = 0.6  # Lowered from 0.6 to accept more detections
FORWARD_DURATION = 3.0  # seconds for circle
TURN_DURATION = 3.0     # seconds for triangle and square
COOLDOWN_TIME = 5.0     # seconds before accepting new detection
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# Shape-to-action mapping
SHAPE_ACTIONS = {
   'circle': 'move_forward',
   'square': 'turn_left',
   'triangle': 'turn_right'
}

# HTML template for web interface
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Robot Vision - Shape Detection</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            background-color: #1a1a1a;
            color: #ffffff;
            margin: 0;
            padding: 20px;
            display: flex;
            flex-direction: column;
            align-items: center;
        }
        h1 {
            color: #00ff00;
            margin-bottom: 10px;
        }
        .container {
            max-width: 900px;
            width: 100%;
        }
        .video-container {
            position: relative;
            background-color: #000;
            border: 3px solid #00ff00;
            border-radius: 10px;
            overflow: hidden;
            margin: 20px 0;
        }
        img {
            width: 100%;
            height: auto;
            display: block;
        }
        .info-panel {
            background-color: #2a2a2a;
            border: 2px solid #00ff00;
            border-radius: 10px;
            padding: 20px;
            margin-top: 20px;
        }
        .info-row {
            display: flex;
            justify-content: space-between;
            padding: 10px 0;
            border-bottom: 1px solid #444;
        }
        .info-row:last-child {
            border-bottom: none;
        }
        .label {
            font-weight: bold;
            color: #00ff00;
        }
        .value {
            color: #ffffff;
        }
        .status-ready {
            color: #00ff00;
        }
        .status-executing {
            color: #ff0000;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🤖 Robot Vision - Shape Detection</h1>
        <p>Live feed from robot camera with real-time shape detection</p>
        
        <div class="video-container">
            <img src="{{ url_for('video_feed') }}" alt="Robot Camera Feed">
        </div>
        
        <div class="info-panel">
            <h2>System Information</h2>
            <div class="info-row">
                <span class="label">Model:</span>
                <span class="value">shape_model_float16.tflite</span>
            </div>
            <div class="info-row">
                <span class="label">Confidence Threshold:</span>
                <span class="value">60%</span>
            </div>
            <div class="info-row">
                <span class="label">Resolution:</span>
                <span class="value">640x480</span>
            </div>
            <div class="info-row">
                <span class="label">Detected Shapes:</span>
                <span class="value">Circle → Forward | Square → Left | Triangle → Right</span>
            </div>
        </div>
    </div>
</body>
</html>
"""

class ShapeRobotController:
   def __init__(self):
       # Initialize AUPPBot
       self.robot = AUPPBot()
       print("✓ AUPPBot initialized")
      
       # Center servos at startup
       self.robot.servo1.center()
       self.robot.servo2.center()
       print("✓ Servos centered")
      
       # Load TFLite model
       self.interpreter = tflite.Interpreter(model_path=MODEL_PATH)
       self.interpreter.allocate_tensors()
      
       # Get input and output details
       self.input_details = self.interpreter.get_input_details()
       self.output_details = self.interpreter.get_output_details()
      
       # State tracking
       self.is_executing = False
       self.last_detection_time = 0
       self.last_shape = None
       
       # Store latest detection info for display
       self.latest_shape = None
       self.latest_confidence = 0.0
       
       # Camera and frame storage
       self.camera = None
       self.output_frame = None
       self.lock = threading.Lock()
      
       # Setup signal handler for safe shutdown
       signal.signal(signal.SIGINT, self.signal_handler)
      
       print("✓ Shape Recognition Robot initialized")
       print(f"✓ Model loaded: {MODEL_PATH}")
       print(f"✓ Confidence threshold: {CONFIDENCE_THRESHOLD}")
       print(f"✓ Forward duration: {FORWARD_DURATION}s, Turn duration: {TURN_DURATION}s")
  
   def signal_handler(self, sig, frame):
       """Handle Ctrl+C for safe shutdown"""
       print("\n\n🛑 Shutdown signal received...")
       self.safe_shutdown()
       sys.exit(0)
  
   def safe_shutdown(self):
       """Safely stop motors and center servos"""
       print("🔧 Stopping motors...")
       self.robot.stop_all()
       print("🔧 Centering servos...")
       self.robot.servo1.center()
       self.robot.servo2.center()
       print("✓ Robot stopped safely")
  
   def preprocess_frame(self, frame):
       """Prepare frame for model input"""
       # Resize to model input size
       input_shape = self.input_details[0]['shape']
       img_height, img_width = input_shape[1], input_shape[2]
      
       img = cv2.resize(frame, (img_width, img_height))
       img = img.astype(np.float32) / 255.0
       img = np.expand_dims(img, axis=0)
      
       return img
  
   def get_best_detection(self, predictions):
       """
       Extract the shape with highest confidence from model output
       Returns: (shape_name, confidence) or (None, 0)
       """
       # Assuming model outputs: [circle_conf, square_conf, triangle_conf]
       shape_names = ['circle', 'square', 'triangle']
      
       # Get confidence scores (adjust based on your model's output format)
       confidences = predictions[0]  # Shape: [1, 3] → [3]
      
       # Find best detection
       best_idx = np.argmax(confidences)
       best_conf = confidences[best_idx]
       best_shape = shape_names[best_idx]
      
       return best_shape, float(best_conf)
  
   def execute_action(self, shape):
       """Execute robot action based on detected shape"""
       action = SHAPE_ACTIONS.get(shape)
       speed = 20  # TURN_SPEED from otdg.py
      
       if action == 'move_forward':
           print(f"🤖 ACTION: Moving forward for {FORWARD_DURATION}s")
           # Stop all motors first
           self.robot.stop_all()
           time.sleep(0.5)
           # All motors forward
           self.robot.motor1.forward(speed)
           self.robot.motor2.forward(speed)
           self.robot.motor3.forward(speed)
           self.robot.motor4.forward(speed)
           # Execute for forward duration
           time.sleep(FORWARD_DURATION)
          
       elif action == 'turn_left':
           print(f"🤖 ACTION: Turning left for {TURN_DURATION}s")
           print(f"   Motors: M1,M2 → backward(-{speed}), M3,M4 → forward(+{speed})")
           # Stop all motors first
           self.robot.stop_all()
           time.sleep(0.5)
           # Turn left - exact pattern from otdg.py
           self.robot.motor1.speed(-speed)  # motors 1,2 backward (left side)
           self.robot.motor2.speed(-speed)
           self.robot.motor3.speed(speed)   # motors 3,4 forward (right side)
           self.robot.motor4.speed(speed)
           # Execute for turn duration
           time.sleep(TURN_DURATION)
           # Move forward after turn
           print(f"🤖 Moving forward after turn for 1s")
           self.robot.stop_all()
           time.sleep(0.2)
           self.robot.motor1.forward(speed)
           self.robot.motor2.forward(speed)
           self.robot.motor3.forward(speed)
           self.robot.motor4.forward(speed)
           time.sleep(1.0)
          
       elif action == 'turn_right':
           print(f"🤖 ACTION: Turning right for {TURN_DURATION}s")
           print(f"   Motors: M1,M2 → forward(+{speed}), M3,M4 → backward(-{speed})")
           # Stop all motors first
           self.robot.stop_all()
           time.sleep(0.5)
           # Turn right - exact pattern from otdg.py
           self.robot.motor1.speed(speed)    # motors 1,2 forward (left side)
           self.robot.motor2.speed(speed)
           self.robot.motor3.speed(-speed)   # motors 3,4 backward (right side)
           self.robot.motor4.speed(-speed)
           # Execute for turn duration
           time.sleep(TURN_DURATION)
           # Move forward after turn
           print(f"🤖 Moving forward after turn for 1s")
           self.robot.stop_all()
           time.sleep(0.2)
           self.robot.motor1.forward(speed)
           self.robot.motor2.forward(speed)
           self.robot.motor3.forward(speed)
           self.robot.motor4.forward(speed)
           time.sleep(1.0)
      
       # Stop motors and center servos
       self.robot.stop_all()
       self.robot.servo1.center()
       self.robot.servo2.center()
       print("🤖 ACTION: Stopped & Servos Centered")
  
   def should_accept_detection(self, shape, confidence):
       """
       Determine if detection should trigger an action
       Prevents repeated actions for same shape
       """
       current_time = time.time()
      
       # Check confidence threshold
       if confidence < CONFIDENCE_THRESHOLD:
           return False
      
       # Check if still executing previous action
       if self.is_executing:
           return False
      
       # Check cooldown period
       if current_time - self.last_detection_time < COOLDOWN_TIME:
           return False
      
       # Accept if it's a new shape or enough time has passed
       if shape != self.last_shape or current_time - self.last_detection_time > 5.0:
           return True
      
       return False
  
   def draw_info_on_frame(self, frame):
       """Draw detection information on the frame"""
       # Create a copy to draw on
       display_frame = frame.copy()
       
       # Draw detection info
       if self.latest_shape and self.latest_confidence > 0:
           # Determine color based on confidence
           if self.latest_confidence >= CONFIDENCE_THRESHOLD:
               color = (0, 255, 0)  # Green for accepted
               status = "ACCEPTED"
           else:
               color = (0, 165, 255)  # Orange for low confidence
               status = "LOW CONF"
           
           # Draw background rectangle for text
           cv2.rectangle(display_frame, (10, 10), (400, 80), (0, 0, 0), -1)
           
           # Draw shape and confidence
           text = f"Shape: {self.latest_shape.upper()}"
           cv2.putText(display_frame, text, (20, 35), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
           
           conf_text = f"Confidence: {self.latest_confidence:.2%}"
           cv2.putText(display_frame, conf_text, (20, 60), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
       
       # Draw status indicator
       if self.is_executing:
           status_text = "STATUS: EXECUTING ACTION"
           status_color = (0, 0, 255)  # Red
       else:
           status_text = "STATUS: READY"
           status_color = (0, 255, 0)  # Green
       
       cv2.rectangle(display_frame, (10, 90), (350, 120), (0, 0, 0), -1)
       cv2.putText(display_frame, status_text, (20, 110), 
                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
       
       return display_frame
  
   def process_frame(self, frame):
       """Main processing loop for each frame"""
       # Preprocess
       input_data = self.preprocess_frame(frame)
      
       # Run inference
       self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
       self.interpreter.invoke()
       predictions = self.interpreter.get_tensor(self.output_details[0]['index'])
      
       # Get best detection
       shape, confidence = self.get_best_detection(predictions)
       
       # Store for display
       self.latest_shape = shape
       self.latest_confidence = confidence
      
       # Log detection
       print(f"📊 Detected: {shape.upper()} ({confidence:.2%})", end='')
      
       # Check if we should act on this detection
       if self.should_accept_detection(shape, confidence):
           print(" → ACCEPTED ✓")
          
           # Update state
           self.is_executing = True
           self.last_shape = shape
           self.last_detection_time = time.time()
          
           # Execute action
           self.execute_action(shape)
          
           # Reset state
           self.is_executing = False
          
       else:
           if confidence < CONFIDENCE_THRESHOLD:
               print(" → IGNORED (low confidence)")
           elif self.is_executing:
               print(" → IGNORED (executing)")
           else:
               print(" → IGNORED (same shape)")
  
   def camera_loop(self):
       """Continuous camera processing loop"""
       self.camera = cv2.VideoCapture(0)
       self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
       self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
       
       if not self.camera.isOpened():
           print("❌ Error: Cannot open camera")
           return
       
       print(f"✓ Camera initialized at {CAMERA_WIDTH}x{CAMERA_HEIGHT}")
       
       while True:
           ret, frame = self.camera.read()
           
           if not ret:
               print("❌ Error: Cannot read frame")
               break
           
           # Process frame
           self.process_frame(frame)
           
           # Draw info on frame
           display_frame = self.draw_info_on_frame(frame)
           
           # Store frame for web streaming
           with self.lock:
               self.output_frame = display_frame.copy()
   
   def generate_frames(self):
       """Generator function for streaming frames to web"""
       while True:
           with self.lock:
               if self.output_frame is None:
                   continue
               
               # Encode frame as JPEG
               ret, buffer = cv2.imencode('.jpg', self.output_frame)
               if not ret:
                   continue
               
               frame_bytes = buffer.tobytes()
           
           # Yield frame in byte format
           yield (b'--frame\r\n'
                  b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
           
           time.sleep(0.033)  # ~30 FPS

# Flask app setup
app = Flask(__name__)
robot = None

@app.route('/')
def index():
    """Render main page"""
    return render_template_string(HTML_TEMPLATE)

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(robot.generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

def run_flask():
    """Run Flask server"""
    print("\n" + "="*60)
    print("🌐 WEB SERVER STARTING")
    print("="*60)
    print(f"📡 Open your browser and go to: http://localhost:5000")
    print(f"📡 Or from another device: http://<your-robot-ip>:5000")
    print("="*60 + "\n")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)

# Main execution
if __name__ == "__main__":
    robot = ShapeRobotController()
    
    # Start camera processing in background thread
    camera_thread = threading.Thread(target=robot.camera_loop, daemon=True)
    camera_thread.start()
    
    print("✓ Camera thread started")
    
    # Start Flask web server (this blocks)
    try:
        run_flask()
    except KeyboardInterrupt:
        print("\n🛑 Shutting down...")
        robot.safe_shutdown()