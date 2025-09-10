#!/usr/bin/env python3
"""
Test GUI to check if Tkinter is working properly
"""

import tkinter as tk
from tkinter import ttk, messagebox
import sys

def test_basic_gui():
    """Test basic GUI functionality."""
    root = tk.Tk()
    root.title("GUI Test")
    root.geometry("400x300")
    
    # Add some basic widgets
    label = tk.Label(root, text="GUI Test - If you see this, Tkinter is working!", 
                     font=('Arial', 12), wraplength=350)
    label.pack(pady=20)
    
    def show_message():
        messagebox.showinfo("Success", "GUI is working correctly!")
    
    button = tk.Button(root, text="Test Button", command=show_message,
                      font=('Arial', 11))
    button.pack(pady=10)
    
    # Add some info
    info_text = f"""
System Info:
Python: {sys.version.split()[0]}
Tkinter: Available
Platform: {sys.platform}

If you can see this window and click the button,
your GUI environment is working correctly.
"""
    
    info_label = tk.Label(root, text=info_text, font=('Arial', 9), 
                         justify=tk.LEFT, wraplength=350)
    info_label.pack(pady=20)
    
    # Center the window
    root.update_idletasks()
    x = (root.winfo_screenwidth() // 2) - (root.winfo_width() // 2)
    y = (root.winfo_screenheight() // 2) - (root.winfo_height() // 2)
    root.geometry(f"+{x}+{y}")
    
    print("GUI window should be visible now...")
    root.mainloop()

if __name__ == "__main__":
    print("Testing GUI functionality...")
    try:
        test_basic_gui()
        print("GUI test completed successfully!")
    except Exception as e:
        print(f"GUI test failed: {e}")
        print("There might be an issue with your display or Tkinter installation.")