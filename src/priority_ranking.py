import numpy as np

def calculate_discovery_priority_score(mean_bg, std_bg, target_bg=1.5, kappa=2.0):
    """
    Discovery Priority Score (DPS) based on Expected Improvement / UCB logic.
    Identifies MOFs that are likely in the target region but also have high 
    uncertainty/novelty exploration value.
    
    target_bg: The scientific goal (e.g., target band gap of 1.5 eV)
    kappa: Controls exploration (uncertainty weight) vs exploitation (performance weight)
    """
    # Inverse distance to target
    performance_score = 1.0 / (np.abs(mean_bg - target_bg) + 1e-6)
    
    # Discovery Priority = performance + (uncertainty * kappa)
    dps = performance_score + (kappa * std_bg)
    return dps

if __name__ == "__main__":
    # Test cases
    print(f"Sure thing (1.5 eV, low risk): {calculate_discovery_priority_score(1.5, 0.05):.4f}")
    print(f"Risky discovery (1.4 eV, high risk): {calculate_discovery_priority_score(1.4, 0.4):.4f}")
    print(f"Boring outlier (5.0 eV, low risk): {calculate_discovery_priority_score(5.0, 0.05):.4f}")
