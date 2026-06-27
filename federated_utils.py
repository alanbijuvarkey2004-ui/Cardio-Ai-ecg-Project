# src/federated_utils.py

def simulate_federated_update(model):
    """
    Simulates sending model weights to a central server 
    without sending raw patient ECG data.
    """
    weights = model.get_weights()
    print("🔒 Encrypting Local Weights...")
    print("📡 Sending Weight Gradients to Global Server...")
    return True # Weights shared, privacy maintained.