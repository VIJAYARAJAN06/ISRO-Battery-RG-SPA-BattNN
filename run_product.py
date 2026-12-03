"""
Main Product Entry Point
Unified 2-RC RG-SPA-BattNN Platform - Stage 7

Launches the local FastAPI REST server and web dashboard.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import uvicorn

from custom_bms_pinn.product.api import app

def main():
    print("=" * 70)
    print("STARTING RG-SPA BattNN REAL-TIME BATTERY MODELING PLATFORM")
    print("=" * 70)
    print("Host: 127.0.0.1 | Port: 8000")
    print("Dashboard: http://127.0.0.1:8000/dashboard")
    print("API Docs:  http://127.0.0.1:8000/docs")
    print("=" * 70)

    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")

if __name__ == "__main__":
    main()

