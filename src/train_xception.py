"""
train_xception.py
-----------------
Convenience script to train Xception Net deepfake detector.
"""

import sys
from train import main

if __name__ == "__main__":
    if "--model" not in sys.argv:
        sys.argv.extend(["--model", "xception"])
    main()
