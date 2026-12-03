"""
Verify Release Candidate Environment and Dependencies
Unified 2-RC RG-SPA-BattNN Platform - Release v1.0.0-rc1
"""

import sys

def verify_environment():
    print("=" * 60)
    print("Unified 2-RC RG-SPA-BattNN - Environment Verification")
    print("=" * 60)
    print(f"Python Version: {sys.version}")
    assert sys.version_info >= (3, 10), "Python 3.10+ required"

    required_packages = [
        ("torch", "PyTorch"),
        ("numpy", "NumPy"),
        ("pandas", "Pandas"),
        ("scipy", "SciPy"),
        ("sklearn", "Scikit-Learn"),
        ("fastapi", "FastAPI"),
        ("uvicorn", "Uvicorn"),
        ("pydantic", "Pydantic"),
        ("pytest", "PyTest")
    ]

    all_passed = True
    for pkg_name, label in required_packages:
        try:
            mod = __import__(pkg_name)
            version = getattr(mod, "__version__", "unknown")
            print(f"  [PASS] {label:<15}: {version}")
        except ImportError as e:
            print(f"  [FAIL] {label:<15}: NOT FOUND ({e})")
            all_passed = False

    print("=" * 60)
    if all_passed:
        print("ENVIRONMENT VERIFICATION SUCCESSFUL: All dependencies satisfied.")
    else:
        print("ENVIRONMENT VERIFICATION FAILED: Please install missing packages.")
        sys.exit(1)

if __name__ == "__main__":
    verify_environment()

