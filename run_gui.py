#!/usr/bin/env python3
"""
Book Recommendation System - GUI Launcher
Choose between different interface options
"""

import tkinter as tk
from tkinter import ttk, messagebox
import subprocess
import sys
import os

class LauncherGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("📚 Book Recommendation System - Launcher")
        self.root.geometry("600x500")
        self.root.configure(bg='#f8f9fa')
        
        self.create_widgets()
        self.center_window()
    
    def create_widgets(self):
        """Create the launcher interface."""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="30")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Title
        title_label = ttk.Label(main_frame, text="📚 Book Recommendation System", 
                               font=('Arial', 20, 'bold'))
        title_label.pack(pady=(0, 10))
        
        subtitle_label = ttk.Label(main_frame, text="Choose your preferred interface", 
                                  font=('Arial', 12))
        subtitle_label.pack(pady=(0, 30))
        
        # Interface options
        self.create_option_card(main_frame, 
                               "🖥️ Simple GUI (Recommended)", 
                               "Clean, user-friendly interface\nPerfect for trying out the system",
                               self.launch_simple_gui,
                               "#3498db")
        
        self.create_option_card(main_frame, 
                               "📊 Advanced GUI", 
                               "Full-featured interface with analytics\nIncludes charts and detailed analysis",
                               self.launch_advanced_gui,
                               "#9b59b6")
        
        self.create_option_card(main_frame, 
                               "💻 Command Line Demo", 
                               "Quick demonstration in terminal\nFast overview of capabilities",
                               self.launch_demo,
                               "#27ae60")
        
        self.create_option_card(main_frame, 
                               "📈 Full Evaluation", 
                               "Complete system evaluation\nPerformance metrics and analysis",
                               self.launch_evaluation,
                               "#e74c3c")
        
        # Footer
        footer_frame = ttk.Frame(main_frame)
        footer_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=(30, 0))
        
        ttk.Label(footer_frame, text="💡 Tip: Start with Simple GUI if you're new to the system", 
                 font=('Arial', 10, 'italic')).pack()
    
    def create_option_card(self, parent, title, description, command, color):
        """Create an option card."""
        # Card frame
        card_frame = ttk.Frame(parent, relief=tk.RAISED, borderwidth=1)
        card_frame.pack(fill=tk.X, pady=10, padx=20)
        
        # Content frame
        content_frame = ttk.Frame(card_frame, padding="20")
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Title
        title_label = ttk.Label(content_frame, text=title, font=('Arial', 14, 'bold'))
        title_label.pack(anchor=tk.W)
        
        # Description
        desc_label = ttk.Label(content_frame, text=description, font=('Arial', 10))
        desc_label.pack(anchor=tk.W, pady=(5, 15))
        
        # Launch button
        launch_btn = ttk.Button(content_frame, text="Launch", command=command)
        launch_btn.pack(anchor=tk.E)
    
    def launch_simple_gui(self):
        """Launch the simple GUI."""
        try:
            self.root.destroy()
            subprocess.run([sys.executable, "simple_gui.py"])
        except Exception as e:
            messagebox.showerror("Error", f"Failed to launch Simple GUI: {str(e)}")
    
    def launch_advanced_gui(self):
        """Launch the advanced GUI."""
        try:
            self.root.destroy()
            subprocess.run([sys.executable, "gui_app.py"])
        except Exception as e:
            messagebox.showerror("Error", f"Failed to launch Advanced GUI: {str(e)}")
    
    def launch_demo(self):
        """Launch the command line demo."""
        try:
            if sys.platform.startswith('win'):
                subprocess.run([sys.executable, "demo.py"], creationflags=subprocess.CREATE_NEW_CONSOLE)
            else:
                # For macOS/Linux, try to open in a new terminal
                if sys.platform == 'darwin':  # macOS
                    script = f'tell application "Terminal" to do script "cd {os.getcwd()} && python3 demo.py"'
                    subprocess.run(['osascript', '-e', script])
                else:  # Linux
                    subprocess.run(['gnome-terminal', '--', 'python3', 'demo.py'])
        except Exception as e:
            messagebox.showerror("Error", f"Failed to launch demo: {str(e)}\nTry running 'python3 demo.py' manually in terminal.")
    
    def launch_evaluation(self):
        """Launch the full evaluation."""
        try:
            if sys.platform.startswith('win'):
                subprocess.run([sys.executable, "main.py"], creationflags=subprocess.CREATE_NEW_CONSOLE)
            else:
                # For macOS/Linux
                if sys.platform == 'darwin':  # macOS
                    script = f'tell application "Terminal" to do script "cd {os.getcwd()} && python3 main.py"'
                    subprocess.run(['osascript', '-e', script])
                else:  # Linux
                    subprocess.run(['gnome-terminal', '--', 'python3', 'main.py'])
        except Exception as e:
            messagebox.showerror("Error", f"Failed to launch evaluation: {str(e)}\nTry running 'python3 main.py' manually in terminal.")
    
    def center_window(self):
        """Center the window on screen."""
        self.root.update_idletasks()
        x = (self.root.winfo_screenwidth() // 2) - (self.root.winfo_width() // 2)
        y = (self.root.winfo_screenheight() // 2) - (self.root.winfo_height() // 2)
        self.root.geometry(f"+{x}+{y}")

def main():
    """Run the launcher."""
    root = tk.Tk()
    app = LauncherGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()