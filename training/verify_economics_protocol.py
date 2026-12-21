"""Compatibility entry for the Economics reference checks."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.verify import main


if __name__ == "__main__":
    main(Path(sys.argv[1]))
