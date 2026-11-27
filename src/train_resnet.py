"""
train_resnet.py
---------------
Convenience script to train ResNet-50 deepfake detector.
"""

import sys
from train import main

if __name__ == "__main__":
    if "--model" not in sys.argv:
        sys.argv.extend(["--model", "resnet50"])
    main()
