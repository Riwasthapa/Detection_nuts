import sys
print(f"Python: {sys.version}")
print(f"Executable: {sys.executable}")
print(f"Path: {sys.path}")

try:
    import numpy
    print(f"Numpy: {numpy.__version__} @ {numpy.__file__}")
except Exception as e:
    print(f"Numpy Error: {e}")

try:
    import torch
    print(f"Torch: {torch.__version__} @ {torch.__file__}")
except Exception as e:
    print(f"Torch Error: {e}")

try:
    import ultralytics
    print(f"Ultralytics: {ultralytics.__version__} @ {ultralytics.__file__}")
except Exception as e:
    print(f"Ultralytics Error: {e}")
