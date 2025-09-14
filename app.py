from flask import Flask, request, render_template, redirect, url_for
import os
from ultralytics import YOLO

# Initialize Flask app
app = Flask(__name__)

# Folder to save uploaded imagesv
UPLOAD_FOLDER = os.path.join('static', 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Make sure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load the YOLO model
model = YOLO('best.pt')

# Define class labels
class_list = [
    'camouflage_soldier',
    'weapon',
    'military_tank',
    'military_truck',
    'military_vehicle',
    'civilian',
    'soldier',
    'civilian_vehicle',
    'military_artillery',
    'trench',
    'military_aircraft',
    'military_warship'
]

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        file = request.files['file']
        if file:
            filename = file.filename
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)

            # Run YOLO prediction
            results = model(file_path)
            if results and results[0].boxes and len(results[0].boxes.conf) > 0:
                confidences = results[0].boxes.conf.cpu().numpy()
                best_idx = int(results[0].boxes.conf.argmax())
                zero_idx = int(results[0].boxes.cls[best_idx].item())
                class_name = class_list[zero_idx]
                prediction = class_name
                confidence = float(confidences[best_idx])
                return render_template('result.html', prediction=prediction, filename=filename, confidence=confidence)
            else:
                return render_template('result.html', prediction="No object detected", filename=filename, confidence=0)
    return render_template('upload.html')

if __name__ == '__main__':
    app.run(debug=False, port=5000)