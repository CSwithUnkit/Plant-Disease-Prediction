"""
PlantCare AI - Flask Backend API
Provides prediction endpoint for frontend
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import io
import base64

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend communication

# ============================================
# RESNET-9 MODEL ARCHITECTURE
# ============================================

def ConvBlock(in_channels, out_channels, pool=False):
    layers = [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    ]
    if pool:
        layers.append(nn.MaxPool2d(4))
    return nn.Sequential(*layers)


class ResNet9(nn.Module):
    def __init__(self, in_channels, num_diseases):
        super().__init__()
        
        self.conv1 = ConvBlock(in_channels, 64)
        self.conv2 = ConvBlock(64, 128, pool=True)
        self.res1 = nn.Sequential(ConvBlock(128, 128), ConvBlock(128, 128))
        
        self.conv3 = ConvBlock(128, 256, pool=True)
        self.conv4 = ConvBlock(256, 512, pool=True)
        self.res2 = nn.Sequential(ConvBlock(512, 512), ConvBlock(512, 512))
        
        self.classifier = nn.Sequential(
            nn.MaxPool2d(4),
            nn.Flatten(),
            nn.Linear(512, num_diseases)
        )
        
    def forward(self, xb):
        out = self.conv1(xb)
        out = self.conv2(out)
        out = self.res1(out) + out
        out = self.conv3(out)
        out = self.conv4(out)
        out = self.res2(out) + out
        out = self.classifier(out)
        return out


# ============================================
# CLASS NAMES
# ============================================
class_names = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust',
    'Apple___healthy', 'Blueberry___healthy',
    'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
    'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight',
    'Corn_(maize)___healthy', 'Grape___Black_rot', 'Grape___Esca_(Black_Measles)',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot',
    'Peach___healthy', 'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy',
    'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy',
    'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew',
    'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot',
    'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

# ============================================
# DISEASE INFO DATABASE
# ============================================
disease_info = {
    'Apple___Apple_scab': {
        'plant': 'Apple', 'disease': 'Apple Scab',
        'symptoms': 'Olive-brown spots on leaves, dark lesions on fruit, premature leaf drop',
        'treatment': 'Remove fallen leaves, apply fungicides (captan, myclobutanil), plant resistant varieties'
    },
    'Tomato___Late_blight': {
        'plant': 'Tomato', 'disease': 'Late Blight',
        'symptoms': 'Dark brown spots on leaves, white fuzzy growth, rapid plant death, fruit rot',
        'treatment': 'Remove infected plants immediately, apply copper fungicides, improve air circulation'
    },
    'Tomato___Early_blight': {
        'plant': 'Tomato', 'disease': 'Early Blight',
        'symptoms': 'Concentric rings (bulls-eye pattern) on older leaves, yellowing, leaf drop',
        'treatment': 'Remove affected leaves, apply chlorothalonil fungicide, mulch to prevent soil splash'
    },
    'Potato___Late_blight': {
        'plant': 'Potato', 'disease': 'Late Blight',
        'symptoms': 'Dark lesions on leaves, white growth on undersides, tuber rot',
        'treatment': 'Destroy infected plants, apply metalaxyl or chlorothalonil, plant certified seed potatoes'
    },
}

# Add default info for remaining classes
for class_name in class_names:
    if class_name not in disease_info:
        plant = class_name.split('___')[0].replace('_', ' ')
        disease = class_name.split('___')[1].replace('_', ' ')
        if 'healthy' in disease.lower():
            disease_info[class_name] = {
                'plant': plant, 'disease': 'Healthy',
                'symptoms': 'No disease detected. Plant appears healthy.',
                'treatment': 'Continue regular care and monitoring.'
            }
        else:
            disease_info[class_name] = {
                'plant': plant, 'disease': disease,
                'symptoms': 'Disease symptoms present on plant tissue.',
                'treatment': 'Consult agricultural extension service for detailed treatment.'
            }


# ============================================
# LOAD MODEL
# ============================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🔧 Using device: {device}")

model = ResNet9(3, len(class_names))

try:
    model.load_state_dict(torch.load('plant-disease-model.pth', map_location=device))
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")

model = model.to(device)
model.eval()

# ============================================
# IMAGE PREPROCESSING
# ============================================
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])


# ============================================
# API ENDPOINTS
# ============================================

@app.route('/')
def home():
    return jsonify({
        'message': 'PlantCare AI Backend API',
        'status': 'running',
        'version': '1.0',
        'endpoints': {
            '/predict': 'POST - Upload image for disease prediction'
        }
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    Prediction endpoint
    Accepts: multipart/form-data with 'image' file
    Returns: JSON with prediction results
    """
    try:
        # Check if image is in request
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        
        # Read and preprocess image
        image = Image.open(io.BytesIO(file.read())).convert('RGB')
        img_tensor = transform(image).unsqueeze(0).to(device)
        
        # Make prediction
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)
        
        # Get prediction details
        predicted_class = class_names[predicted_idx.item()]
        confidence_score = confidence.item() * 100
        
        # Get disease information
        info = disease_info.get(predicted_class, {})
        
        # Return results
        return jsonify({
            'success': True,
            'prediction': {
                'class': predicted_class,
                'plant': info.get('plant', 'Unknown'),
                'disease': info.get('disease', 'Unknown'),
                'confidence': round(confidence_score, 2),
                'symptoms': info.get('symptoms', 'N/A'),
                'treatment': info.get('treatment', 'N/A')
            }
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


if __name__ == '__main__':
    print("\n" + "="*50)
    print("🌿 PlantCare AI Backend Starting...")
    print("="*50)
    print(f"📊 Model: ResNet-9")
    print(f"🎯 Classes: {len(class_names)}")
    print(f"💻 Device: {device}")
    print("="*50 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
