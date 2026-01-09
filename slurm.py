import torch
import sys
import socket
import datetime

print("=" * 50)
print(f"Job running on node: {socket.gethostname()}")
print(f"Python version: {sys.version}")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Current time: {datetime.datetime.now()}")
print("=" * 50)

# Simple calculation
result = sum(i**2 for i in range(1000))
print(f"Sum of squares 0-999: {result}")
