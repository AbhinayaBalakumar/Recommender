#!/usr/bin/env python3
"""
Quick Start Script for Book Recommendation System
Automatically launches the best interface for your system
"""

import sys
import subprocess
import os

def main():
    print("🚀 Book Recommendation System - Quick Start")
    print("=" * 50)
    
    # Check if GUI is available
    try:
        import tkinter
        gui_available = True
    except ImportError:
        gui_available = False
    
    if gui_available:
        print("✅ GUI interface available")
        print("🖥️  Launching Simple GUI...")
        print("\n💡 Tip: You can also run 'python3 run_gui.py' to see all interface options")
        print()
        
        try:
            subprocess.run([sys.executable, "simple_gui.py"])
        except KeyboardInterrupt:
            print("\n👋 Thanks for using the Book Recommendation System!")
        except Exception as e:
            print(f"❌ Error launching GUI: {e}")
            print("🔄 Falling back to command line demo...")
            subprocess.run([sys.executable, "demo.py"])
    else:
        print("⚠️  GUI not available, launching command line demo...")
        subprocess.run([sys.executable, "demo.py"])

if __name__ == "__main__":
    main()