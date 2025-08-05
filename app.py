from flask import Flask, render_template, request, redirect, url_for, session, flash
import os
import shutil
import uuid
from werkzeug.utils import secure_filename
from ultralytics import YOLO
import easyocr
import re

app = Flask(__name__)
app.secret_key = 'your-secret-key-123'  # Change this to a random secret key

# Configuration
UPLOAD_FOLDER = 'static/uploads'
PROCESSED_FOLDER = 'static/processed'
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['PROCESSED_FOLDER'] = PROCESSED_FOLDER

# Initialize models (with error handling)
try:
    yolo_model = YOLO("models/best_v8.pt")
    ocr_reader = easyocr.Reader(['en'])
except Exception as e:
    print(f"Error loading models: {e}")
    exit(1)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def verify_text(text):
    cleaned = re.sub(r'[^A-Z ]+', '', text.upper())
    required = ["INCOME", "TAX", "DEPARTMENT"]
    return all(keyword in cleaned for keyword in required)

@app.route('/', methods=['GET', 'POST'])
def index():
    # Clear any previous results
    session.pop('current_result', None)
    
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file selected')
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            flash('No file selected')
            return redirect(request.url)
        
        if not allowed_file(file.filename):
            flash('Invalid file type. Only JPG, JPEG, PNG allowed.')
            return redirect(request.url)
        
        try:
            # Generate unique filename
            unique_id = uuid.uuid4().hex
            filename = f"{unique_id}_{secure_filename(file.filename)}"
            upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            processed_path = os.path.join(app.config['PROCESSED_FOLDER'], filename)
            
            # Save file
            file.save(upload_path)
            
            # Process with YOLO
            results = yolo_model.predict(upload_path, save=True, save_crop=True, conf=0.7)
            
            # Find IT crop
            it_crop_path = None
            if results and results[0].save_dir:
                base = os.path.basename(upload_path)
                possible_paths = [
                    os.path.join(results[0].save_dir, "crops", "IT", base),
                    os.path.join(results[0].save_dir, "crops", "it", base),
                    os.path.join(results[0].save_dir, base)
                ]
                for path in possible_paths:
                    if os.path.exists(path):
                        it_crop_path = path
                        break
            
            if not it_crop_path:
                flash('No IT section found in document')
                if os.path.exists(upload_path):
                    os.remove(upload_path)
                return redirect(request.url)
            
            # Perform OCR
            text_results = ocr_reader.readtext(it_crop_path)
            recognized_text = " ".join([t[1] for t in text_results]) if text_results else ""
            
            # Verify text
            is_valid = verify_text(recognized_text)
            
            # Move to processed folder
            if os.path.exists(upload_path):
                shutil.move(upload_path, processed_path)
            
            # Clean up YOLO output
            if results and results[0].save_dir and os.path.exists(results[0].save_dir):
                shutil.rmtree(results[0].save_dir, ignore_errors=True)
            
            # Store results
            session['current_result'] = {
                'status': 'valid' if is_valid else 'invalid',
                'image': filename,
                'text': recognized_text
            }
            
            return redirect(url_for('results'))
        
        except Exception as e:
            flash(f'Error processing document: {str(e)}')
            if os.path.exists(upload_path):
                os.remove(upload_path)
            return redirect(request.url)
    
    return render_template('index.html')

@app.route('/results')
def results():
    result = session.get('current_result')
    if not result:
        return redirect(url_for('index'))
    return render_template('results.html', result=result)

if __name__ == '__main__':
    # Create upload directories if they don't exist
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['PROCESSED_FOLDER'], exist_ok=True)
    app.run(host='0.0.0.0', port=10000, debug=True)