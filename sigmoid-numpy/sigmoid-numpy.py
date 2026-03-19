import numpy as np

def sigmoid(x):
    """
    Vectorized sigmoid activation function.
    
    Works with:
    - Scalars
    - Python lists
    - NumPy arrays
    
    Returns:
    - NumPy array of floats
    """
    x = np.array(x, dtype=float)   # ensure NumPy array
    return 1 / (1 + np.exp(-x))
