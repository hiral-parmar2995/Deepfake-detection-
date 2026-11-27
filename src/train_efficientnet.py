"""
train_efficientnet.py
---------------------
Convenience script to train EfficientNet-B0 deepfake detector.
"""

import sys
from train import main

if __name__ == "__main__":
    if "--model" not in sys.argv:
        sys.argv.extend(["--model", "efficientnet"])
    main()
