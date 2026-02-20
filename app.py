# import numpy as np
# from fastapi import FastAPI, UploadFile, File
from PIL import Image
import numpy as np
from tensorflow.keras.models import load_model
from flask import Flask, render_template, request
import base64
import io

app = Flask(__name__)

IMAGE_SIZE = 255
model = load_model('model.keras')

@app.route('/')
def home():
    return render_template('sicklecell.html')

@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return render_template('sicklecell.html', error='No file uploaded')
    file = request.files['file']
    if file.filename == '':
        return render_template('sicklecell.html', error='No file selected')
    
    try:
        image = Image.open(file).convert("RGB")
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG")
        img_data = base64.b64encode(buffered.getvalue()).decode()
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
        image = np.array(image) / 255.0
        image = np.expand_dims(image, axis=0)
        prediction = model.predict(image)
        result = "Positive" if prediction[0][0] > 0.5 else "Negative"
        confidence = float(prediction[0][0])
        return render_template(
            'sicklecell.html',
            prediction=result,
            confidence=confidence,
            img_data=img_data
        )
                           
    except Exception as e:
        return render_template('sicklecell.html', error=str(e))

if __name__ == '__main__':
    app.run(debug=True)

# FASTAPI CODE KEPT FOR REFERENCE
# app = FastAPI()
# model = load_model('model.keras')
# IMAGE_SIZE = 255
# @app.get("/")
# def home():
#     return {"message": "Welcome to my API"}
#     # Preprocess
#     image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
#     image = np.array(image) / 255.0
#     image = np.expand_dims(image, axis=0)

#     # Prediction
#     prediction = model.predict(image)

#     result = "Positive" if prediction[0][0] > 0.5 else "Negative"

#     return {
#         "prediction": result,
#         "confidence": float(prediction[0][0])
#     }
# @app.post("/predict")
# async def predict(file: UploadFile = File(...)):
#     # Read image
#     image_bytes = await file.read()
#     image = Image.open(io.BytesIO(image_bytes))
