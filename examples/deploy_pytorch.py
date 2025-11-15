"""Example: Deploy a PyTorch model using ML-Deploy."""

import numpy as np
import requests
import json

# Configuration
API_URL = "http://localhost:8000"
MODEL_NAME = "mnist_classifier"
MODEL_VERSION = "v1"


def create_sample_pytorch_model():
    """Create a simple PyTorch model for demonstration."""
    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from sklearn.datasets import load_digits
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        
        # Simple neural network
        class SimpleNN(nn.Module):
            def __init__(self):
                super(SimpleNN, self).__init__()
                self.fc1 = nn.Linear(64, 128)
                self.fc2 = nn.Linear(128, 64)
                self.fc3 = nn.Linear(64, 10)
                self.relu = nn.ReLU()
                self.dropout = nn.Dropout(0.2)
            
            def forward(self, x):
                x = self.relu(self.fc1(x))
                x = self.dropout(x)
                x = self.relu(self.fc2(x))
                x = self.dropout(x)
                x = self.fc3(x)
                return x
        
        # Load digits dataset
        digits = load_digits()
        X_train, X_test, y_train, y_test = train_test_split(
            digits.data, digits.target, test_size=0.2, random_state=42
        )
        
        # Normalize data
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        # Convert to tensors
        X_train_t = torch.FloatTensor(X_train)
        y_train_t = torch.LongTensor(y_train)
        X_test_t = torch.FloatTensor(X_test)
        y_test_t = torch.LongTensor(y_test)
        
        # Create model
        model = SimpleNN()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        # Train model
        print("Training PyTorch model...")
        model.train()
        for epoch in range(50):
            optimizer.zero_grad()
            outputs = model(X_train_t)
            loss = criterion(outputs, y_train_t)
            loss.backward()
            optimizer.step()
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/50], Loss: {loss.item():.4f}")
        
        # Evaluate
        model.eval()
        with torch.no_grad():
            test_outputs = model(X_test_t)
            _, predicted = torch.max(test_outputs, 1)
            accuracy = (predicted == y_test_t).sum().item() / len(y_test_t)
        
        print(f"Test accuracy: {accuracy:.4f}")
        
        # Save model
        model_path = "/tmp/mnist_pytorch.pth"
        torch.save({
            'state_dict': model.state_dict(),
            'model_class': 'SimpleNN'
        }, model_path)
        print(f"Model saved to {model_path}")
        
        return model_path, accuracy
    
    except ImportError:
        print("PyTorch not installed. Install with: pip install torch")
        return None, 0


def register_model(model_path, accuracy):
    """Register the model with ML-Deploy."""
    url = f"{API_URL}/models/register"
    
    params = {
        "name": MODEL_NAME,
        "version": MODEL_VERSION,
        "framework": "pytorch",
        "model_path": model_path,
        "description": "MNIST digit classification model using PyTorch"
    }
    
    response = requests.post(url, params=params)
    
    if response.status_code == 200:
        print("✓ Model registered successfully")
        print(f"  Model ID: {response.json()['model_id']}")
    else:
        print(f"✗ Registration failed: {response.text}")
        return False
    
    return True


def load_model():
    """Load the model into memory."""
    url = f"{API_URL}/models/load"
    
    params = {
        "name": MODEL_NAME,
        "version": MODEL_VERSION
    }
    
    response = requests.post(url, params=params)
    
    if response.status_code == 200:
        print("✓ Model loaded successfully")
    else:
        print(f"✗ Loading failed: {response.text}")
        return False
    
    return True


def test_prediction():
    """Test model prediction."""
    url = f"{API_URL}/predict"
    
    # Create sample digit images (8x8 pixels, flattened to 64 features)
    sample_data = [
        np.random.randn(64).tolist(),
        np.random.randn(64).tolist(),
    ]
    
    payload = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "inputs": sample_data
    }
    
    response = requests.post(url, json=payload)
    
    if response.status_code == 200:
        result = response.json()
        print("✓ Prediction successful")
        print(f"  Latency: {result['latency_ms']:.2f}ms")
        
        for i, pred in enumerate(result['predictions']):
            class_idx = np.argmax(pred)
            confidence = pred[class_idx]
            print(f"  Sample {i+1}: Digit {class_idx} (confidence: {confidence:.2%})")
    else:
        print(f"✗ Prediction failed: {response.text}")
        return False
    
    return True


def main():
    """Main execution flow."""
    print("=" * 60)
    print("PyTorch Model Deployment Example")
    print("=" * 60)
    print()
    
    # Step 1: Create and train model
    print("Step 1: Creating and training model...")
    model_path, accuracy = create_sample_pytorch_model()
    if model_path is None:
        return
    print()
    
    # Step 2: Register model
    print("Step 2: Registering model with ML-Deploy...")
    if not register_model(model_path, accuracy):
        return
    print()
    
    # Step 3: Load model
    print("Step 3: Loading model into memory...")
    if not load_model():
        return
    print()
    
    # Step 4: Test prediction
    print("Step 4: Testing prediction...")
    test_prediction()
    print()
    
    print("=" * 60)
    print("Deployment completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
