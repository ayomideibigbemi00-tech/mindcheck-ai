
import sys
import importlib.util

print("PYTHON VERSION:")
print(sys.version)

packages = [
    "pandas",
    "sklearn",
    "torch",
    "transformers",
    "datasets",
    "tokenizers"
]

print("\nPACKAGE CHECK")

for package in packages:
    installed = importlib.util.find_spec(package) is not None

    if installed:
        print(package, "INSTALLED")
    else:
        print(package, "NOT INSTALLED")
