"""Example: Deploy a TensorFlow model using ML-Deploy."""

import numpy as np
import requests
import json

# Configuration
API_URL = "http://localhost:8000"
MODEL_NAME = "iris_classifier"
MODEL_VERSION = "v1"


def create_sample_tensorflow_model():
    """Create a simple TensorFlow model for demonstration."""
    try:
        import tensorflow as tf
        from sklearn.datasets import load_iris
        from sklearn.model_selection import train_test_split
        
        # Load iris dataset
        iris = load_iris()
        X_train, X_test, y_train, y_test = train_test_split(
            iris.data, iris.target, test_size=0.2, random_state=42
        )
        
        # Create simple model
        model = tf.keras.Sequential([
            tf.keras.layers.Dense(16, activation='relu', input_shape=(4,)),
            tf.keras.layers.Dense(8, activation='relu'),
            tf.keras.layers.Dense(3, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Train model
        print("Training TensorFlow model...")
        model.fit(X_train, y_train, epochs=50, batch_size=16, verbose=0)
        
        # Evaluate
        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
        print(f"Test accuracy: {test_acc:.4f}")
        
        # Save model
        model_path = "/tmp/iris_tensorflow"
        model.save(model_path)
        print(f"Model saved to {model_path}")
        
        return model_path, test_acc
    
    except ImportError:
        print("TensorFlow not installed. Install with: pip install tensorflow")
        return None, 0


def register_model(model_path, accuracy):
    """Register the model with ML-Deploy."""
    url = f"{API_URL}/models/register"
    
    params = {
        "name": MODEL_NAME,
        "version": MODEL_VERSION,
        "framework": "tensorflow",
        "model_path": model_path,
        "description": "Iris classification model using TensorFlow"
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
    
    # Sample input (iris flower measurements)
    sample_data = [
        [5.1, 3.5, 1.4, 0.2],  # Setosa
        [6.3, 2.9, 5.6, 1.8],  # Virginica
        [5.9, 3.0, 5.1, 1.8],  # Virginica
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
        print(f"  Predictions: {result['predictions']}")
        
        # Interpret predictions
        class_names = ['Setosa', 'Versicolor', 'Virginica']
        for i, pred in enumerate(result['predictions']):
            class_idx = np.argmax(pred)
            confidence = pred[class_idx]
            print(f"  Sample {i+1}: {class_names[class_idx]} (confidence: {confidence:.2%})")
    else:
        print(f"✗ Prediction failed: {response.text}")
        return False
    
    return True


def main():
    """Main execution flow."""
    print("=" * 60)
    print("TensorFlow Model Deployment Example")
    print("=" * 60)
    print()
    
    # Step 1: Create and train model
    print("Step 1: Creating and training model...")
    model_path, accuracy = create_sample_tensorflow_model()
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
