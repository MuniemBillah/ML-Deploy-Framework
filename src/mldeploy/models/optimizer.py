"""Model optimization utilities for improved inference performance."""

import logging
from typing import Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)


class ModelOptimizer:
    """Optimize models for production inference."""
    
    def __init__(self):
        self.optimization_cache = {}
    
    def optimize_tensorflow(
        self,
        model: Any,
        output_path: str,
        quantization: bool = False,
        **kwargs
    ) -> str:
        """Optimize TensorFlow model.
        
        Args:
            model: TensorFlow model
            output_path: Path to save optimized model
            quantization: Enable quantization
            **kwargs: Additional optimization parameters
            
        Returns:
            Path to optimized model
        """
        try:
            import tensorflow as tf
            
            # Convert to SavedModel format
            tf.saved_model.save(model, output_path)
            
            if quantization:
                # Post-training quantization
                converter = tf.lite.TFLiteConverter.from_saved_model(output_path)
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                tflite_model = converter.convert()
                
                # Save quantized model
                quantized_path = f"{output_path}_quantized.tflite"
                with open(quantized_path, 'wb') as f:
                    f.write(tflite_model)
                
                logger.info(f"Quantized TensorFlow model saved to {quantized_path}")
                return quantized_path
            
            logger.info(f"Optimized TensorFlow model saved to {output_path}")
            return output_path
        except ImportError:
            raise ImportError("TensorFlow is not installed")
    
    def optimize_pytorch(
        self,
        model: Any,
        output_path: str,
        quantization: bool = False,
        example_input: Optional[Any] = None,
        **kwargs
    ) -> str:
        """Optimize PyTorch model.
        
        Args:
            model: PyTorch model
            output_path: Path to save optimized model
            quantization: Enable quantization
            example_input: Example input for tracing
            **kwargs: Additional optimization parameters
            
        Returns:
            Path to optimized model
        """
        try:
            import torch
            
            model.eval()
            
            # TorchScript optimization
            if example_input is not None:
                # Trace the model
                traced_model = torch.jit.trace(model, example_input)
                traced_model.save(f"{output_path}.pt")
                logger.info(f"Traced PyTorch model saved to {output_path}.pt")
            
            if quantization:
                # Dynamic quantization
                quantized_model = torch.quantization.quantize_dynamic(
                    model,
                    {torch.nn.Linear},
                    dtype=torch.qint8
                )
                torch.save(quantized_model.state_dict(), f"{output_path}_quantized.pth")
                logger.info(f"Quantized PyTorch model saved to {output_path}_quantized.pth")
                return f"{output_path}_quantized.pth"
            
            return f"{output_path}.pt"
        except ImportError:
            raise ImportError("PyTorch is not installed")
    
    def convert_to_onnx(
        self,
        model: Any,
        framework: str,
        output_path: str,
        example_input: Any,
        **kwargs
    ) -> str:
        """Convert model to ONNX format.
        
        Args:
            model: Source model
            framework: Source framework (tensorflow, pytorch)
            output_path: Path to save ONNX model
            example_input: Example input for shape inference
            **kwargs: Additional conversion parameters
            
        Returns:
            Path to ONNX model
        """
        onnx_path = f"{output_path}.onnx"
        
        if framework == "pytorch":
            import torch
            
            model.eval()
            torch.onnx.export(
                model,
                example_input,
                onnx_path,
                export_params=True,
                opset_version=kwargs.get('opset_version', 14),
                do_constant_folding=True,
                input_names=kwargs.get('input_names', ['input']),
                output_names=kwargs.get('output_names', ['output']),
                dynamic_axes=kwargs.get('dynamic_axes', {
                    'input': {0: 'batch_size'},
                    'output': {0: 'batch_size'}
                })
            )
            logger.info(f"Converted PyTorch model to ONNX: {onnx_path}")
        
        elif framework == "tensorflow":
            try:
                import tf2onnx
                import tensorflow as tf
                
                spec = (tf.TensorSpec(example_input.shape, tf.float32, name="input"),)
                output_path_onnx = f"{output_path}.onnx"
                
                model_proto, _ = tf2onnx.convert.from_keras(
                    model,
                    input_signature=spec,
                    opset=kwargs.get('opset_version', 14)
                )
                
                with open(output_path_onnx, "wb") as f:
                    f.write(model_proto.SerializeToString())
                
                logger.info(f"Converted TensorFlow model to ONNX: {output_path_onnx}")
                return output_path_onnx
            except ImportError:
                raise ImportError("tf2onnx is not installed. Install with: pip install tf2onnx")
        
        else:
            raise ValueError(f"Unsupported framework for ONNX conversion: {framework}")
        
        return onnx_path
    
    def optimize_onnx(
        self,
        model_path: str,
        output_path: str,
        **kwargs
    ) -> str:
        """Optimize ONNX model.
        
        Args:
            model_path: Path to ONNX model
            output_path: Path to save optimized model
            **kwargs: Additional optimization parameters
            
        Returns:
            Path to optimized model
        """
        try:
            import onnx
            from onnxruntime.transformers import optimizer
            
            # Load model
            model = onnx.load(model_path)
            
            # Optimize
            optimized_model = optimizer.optimize_model(
                model_path,
                model_type=kwargs.get('model_type', 'bert'),
                num_heads=kwargs.get('num_heads', 12),
                hidden_size=kwargs.get('hidden_size', 768)
            )
            
            # Save optimized model
            optimized_model.save_model_to_file(output_path)
            logger.info(f"Optimized ONNX model saved to {output_path}")
            return output_path
        except ImportError:
            raise ImportError(
                "ONNX optimization tools not installed. "
                "Install with: pip install onnx onnxruntime"
            )
    
    def benchmark_model(
        self,
        model: Any,
        framework: str,
        input_data: Any,
        num_iterations: int = 100
    ) -> dict:
        """Benchmark model inference performance.
        
        Args:
            model: Model to benchmark
            framework: Framework type
            input_data: Sample input data
            num_iterations: Number of iterations
            
        Returns:
            Dictionary with performance metrics
        """
        import time
        import numpy as np
        
        latencies = []
        
        # Warmup
        for _ in range(10):
            if framework == "tensorflow":
                _ = model.predict(input_data)
            elif framework == "pytorch":
                import torch
                with torch.no_grad():
                    _ = model(input_data)
            elif framework == "onnx":
                input_name = model.get_inputs()[0].name
                _ = model.run(None, {input_name: input_data})
        
        # Benchmark
        for _ in range(num_iterations):
            start_time = time.perf_counter()
            
            if framework == "tensorflow":
                _ = model.predict(input_data)
            elif framework == "pytorch":
                import torch
                with torch.no_grad():
                    _ = model(input_data)
            elif framework == "onnx":
                input_name = model.get_inputs()[0].name
                _ = model.run(None, {input_name: input_data})
            
            latency = (time.perf_counter() - start_time) * 1000  # Convert to ms
            latencies.append(latency)
        
        latencies = np.array(latencies)
        
        return {
            "mean_latency_ms": float(np.mean(latencies)),
            "median_latency_ms": float(np.median(latencies)),
            "p95_latency_ms": float(np.percentile(latencies, 95)),
            "p99_latency_ms": float(np.percentile(latencies, 99)),
            "min_latency_ms": float(np.min(latencies)),
            "max_latency_ms": float(np.max(latencies)),
            "throughput_qps": 1000.0 / np.mean(latencies)
        }
