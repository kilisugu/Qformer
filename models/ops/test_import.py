import sys
import os
sys.path.append(os.path.dirname(__file__))
try:
    import MultiScaleDeformableAttention
    print("Import successful")
except ImportError as e:
    print(f"Import failed: {e}")
    print(f"Files in {os.path.dirname(__file__)}: {os.listdir(os.path.dirname(__file__))}")
