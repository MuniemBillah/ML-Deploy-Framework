"""Example: Set up A/B testing with two model versions."""

import requests
import numpy as np
from collections import Counter

# Configuration
API_URL = "http://localhost:8000"


def setup_ab_test():
    """Set up an A/B test between two model versions."""
    print("=" * 60)
    print("A/B Testing Setup Example")
    print("=" * 60)
    print()
    
    # First, ensure we have two models registered
    print("Step 1: Verifying models are registered...")
    
    # Register Model A (version 1)
    print("  Registering Model A...")
    response = requests.post(
        f"{API_URL}/models/register",
        params={
            "name": "test_model",
            "version": "v1.0",
            "framework": "sklearn",
            "model_path": "/tmp/model_v1.pkl",
            "description": "Model version 1.0 - baseline"
        }
    )
    print(f"  Model A: {response.status_code}")
    
    # Register Model B (version 2)
    print("  Registering Model B...")
    response = requests.post(
        f"{API_URL}/models/register",
        params={
            "name": "test_model",
            "version": "v2.0",
            "framework": "sklearn",
            "model_path": "/tmp/model_v2.pkl",
            "description": "Model version 2.0 - improved"
        }
    )
    print(f"  Model B: {response.status_code}")
    print()
    
    # Create A/B test experiment
    print("Step 2: Creating A/B test experiment...")
    print("  Traffic split: 70% to v1.0 (control), 30% to v2.0 (treatment)")
    
    # In a real implementation, this would use the AB testing API
    experiment_config = {
        "name": "model_improvement_test",
        "variants": {
            "control": 70.0,  # Model v1.0
            "treatment": 30.0  # Model v2.0
        },
        "model_mapping": {
            "control": "test_model:v1.0",
            "treatment": "test_model:v2.0"
        }
    }
    
    print(f"  Experiment configuration: {experiment_config}")
    print()
    
    # Simulate traffic distribution
    print("Step 3: Simulating traffic distribution...")
    print("  Running 1000 simulated requests...")
    
    # Simulate user assignments
    num_requests = 1000
    assignments = []
    
    for i in range(num_requests):
        # Simulate random assignment based on percentages
        rand = np.random.random() * 100
        if rand < 70:
            variant = "control"
        else:
            variant = "treatment"
        assignments.append(variant)
    
    # Count assignments
    counter = Counter(assignments)
    print(f"\n  Assignment Distribution:")
    print(f"    Control (v1.0):   {counter['control']:4d} requests ({counter['control']/10:.1f}%)")
    print(f"    Treatment (v2.0): {counter['treatment']:4d} requests ({counter['treatment']/10:.1f}%)")
    print()
    
    # Simulate metrics collection
    print("Step 4: Collecting performance metrics...")
    
    # Simulate latency for each variant
    control_latencies = np.random.normal(50, 10, counter['control'])  # 50ms ± 10ms
    treatment_latencies = np.random.normal(45, 8, counter['treatment'])  # 45ms ± 8ms (faster!)
    
    # Simulate success rates
    control_success = np.random.random(counter['control']) < 0.95  # 95% success
    treatment_success = np.random.random(counter['treatment']) < 0.97  # 97% success
    
    print(f"\n  Performance Comparison:")
    print(f"  {'Metric':<20} {'Control (v1.0)':<20} {'Treatment (v2.0)':<20}")
    print(f"  {'-'*60}")
    print(f"  {'Avg Latency (ms)':<20} {np.mean(control_latencies):>18.2f}  {np.mean(treatment_latencies):>18.2f}")
    print(f"  {'P95 Latency (ms)':<20} {np.percentile(control_latencies, 95):>18.2f}  {np.percentile(treatment_latencies, 95):>18.2f}")
    print(f"  {'P99 Latency (ms)':<20} {np.percentile(control_latencies, 99):>18.2f}  {np.percentile(treatment_latencies, 99):>18.2f}")
    print(f"  {'Success Rate':<20} {np.mean(control_success):>18.2%}  {np.mean(treatment_success):>18.2%}")
    print()
    
    # Decision
    print("Step 5: Analysis and Decision...")
    
    latency_improvement = (np.mean(control_latencies) - np.mean(treatment_latencies)) / np.mean(control_latencies)
    success_improvement = (np.mean(treatment_success) - np.mean(control_success)) / np.mean(control_success)
    
    print(f"  Latency improved by: {latency_improvement:.1%}")
    print(f"  Success rate improved by: {success_improvement:.1%}")
    print()
    
    if latency_improvement > 0.05 and success_improvement > 0:
        print("  ✓ Decision: PROMOTE treatment to 100%")
        print("    The new model (v2.0) shows significant improvements!")
        print()
        print("  Rollout plan:")
        print("    - Increase to 50% traffic")
        print("    - Monitor for 24 hours")
        print("    - If stable, increase to 100%")
    else:
        print("  ✗ Decision: KEEP current split")
        print("    Insufficient improvement to warrant full rollout")
    
    print()
    print("=" * 60)
    print("A/B Test Setup Complete!")
    print("=" * 60)


def gradual_rollout_example():
    """Example of gradual canary rollout."""
    print("\n")
    print("=" * 60)
    print("Gradual Canary Rollout Example")
    print("=" * 60)
    print()
    
    traffic_percentages = [10, 25, 50, 75, 100]
    
    print("Canary rollout strategy:")
    print()
    
    for i, percentage in enumerate(traffic_percentages, 1):
        print(f"Stage {i}: {percentage}% traffic to new model")
        print(f"  - Deploy at {percentage}% traffic")
        print(f"  - Monitor metrics for 2 hours")
        print(f"  - Check error rate < 0.1%")
        print(f"  - Check P99 latency < 100ms")
        
        if percentage < 100:
            print(f"  - If healthy, proceed to next stage")
        else:
            print(f"  - If healthy, mark rollout as complete")
        print()
    
    print("Rollback triggers:")
    print("  - Error rate > 1%")
    print("  - P99 latency > 200ms")
    print("  - Manual trigger via API")
    print()
    print("=" * 60)


if __name__ == "__main__":
    setup_ab_test()
    gradual_rollout_example()
