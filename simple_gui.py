#!/usr/bin/env python3
"""
Book Recommendation System - Simple GUI
A clean, user-friendly interface focusing on core functionality
"""

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import pandas as pd
import numpy as np
from threading import Thread

from src.data_processor import DataProcessor
from src.hybrid import HybridRecommender
from src.content_based import ContentBasedFilter

class SimpleBookRecommendationGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("📚 Book Recommendation System")
        self.root.geometry("900x700")
        self.root.configure(bg='#f8f9fa')
        
        # Data and models
        self.books_df = None
        self.hybrid_model = None
        self.content_model = None
        self.user_ratings = {}
        self.is_loading = True
        
        # Create GUI
        self.setup_styles()
        self.create_widgets()
        self.load_data()
    
    def setup_styles(self):
        """Configure visual styles."""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Custom styles
        style.configure('Title.TLabel', font=('Arial', 18, 'bold'), 
                       background='#f8f9fa', foreground='#2c3e50')
        style.configure('Subtitle.TLabel', font=('Arial', 12, 'bold'), 
                       background='#f8f9fa', foreground='#34495e')
        style.configure('Info.TLabel', font=('Arial', 10), 
                       background='#f8f9fa', foreground='#7f8c8d')
        style.configure('Action.TButton', font=('Arial', 11, 'bold'))
    
    def create_widgets(self):
        """Create the main GUI layout."""
        # Main container
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Title
        title_label = ttk.Label(main_frame, text="📚 Book Recommendation System", 
                               style='Title.TLabel')
        title_label.pack(pady=(0, 20))
        
        # Create two-column layout
        content_frame = ttk.Frame(main_frame)
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Left column - User input
        left_frame = ttk.LabelFrame(content_frame, text="👤 Rate Books", padding="15")
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # Right column - Recommendations
        right_frame = ttk.LabelFrame(content_frame, text="🎯 Your Recommendations", padding="15")
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10, 0))
        
        self.create_input_section(left_frame)
        self.create_recommendations_section(right_frame)
        
        # Status bar
        self.status_var = tk.StringVar(value="Loading recommendation system...")
        status_label = ttk.Label(main_frame, textvariable=self.status_var, 
                                style='Info.TLabel', relief=tk.SUNKEN, anchor=tk.W)
        status_label.pack(fill=tk.X, pady=(20, 0))
    
    def create_input_section(self, parent):
        """Create the book rating input section."""
        # Instructions
        instructions = """Rate some books to get personalized recommendations!
Select a book and give it a rating from 1-5 stars."""
        
        ttk.Label(parent, text=instructions, style='Info.TLabel', 
                 wraplength=300).pack(pady=(0, 15))
        
        # Book selection
        ttk.Label(parent, text="Choose a book:", style='Subtitle.TLabel').pack(anchor=tk.W)
        
        self.book_var = tk.StringVar()
        self.book_combo = ttk.Combobox(parent, textvariable=self.book_var, 
                                      width=40, state="readonly")
        self.book_combo.pack(fill=tk.X, pady=(5, 15))
        
        # Rating selection
        ttk.Label(parent, text="Your rating:", style='Subtitle.TLabel').pack(anchor=tk.W)
        
        rating_frame = ttk.Frame(parent)
        rating_frame.pack(fill=tk.X, pady=(5, 15))
        
        self.rating_var = tk.StringVar(value="5")
        for i in range(1, 6):
            ttk.Radiobutton(rating_frame, text=f"{i} ⭐", variable=self.rating_var, 
                           value=str(i)).pack(side=tk.LEFT, padx=(0, 15))
        
        # Add rating button
        ttk.Button(parent, text="➕ Add Rating", command=self.add_rating,
                  style='Action.TButton').pack(pady=(0, 20))
        
        # User's ratings display
        ttk.Label(parent, text="Your ratings:", style='Subtitle.TLabel').pack(anchor=tk.W)
        
        self.ratings_display = scrolledtext.ScrolledText(parent, height=12, width=45,
                                                        font=('Arial', 9))
        self.ratings_display.pack(fill=tk.BOTH, expand=True, pady=(5, 15))
        
        # Action buttons
        button_frame = ttk.Frame(parent)
        button_frame.pack(fill=tk.X)
        
        ttk.Button(button_frame, text="🎯 Get Recommendations", 
                  command=self.get_recommendations, style='Action.TButton').pack(side=tk.LEFT, padx=(0, 10))
        
        ttk.Button(button_frame, text="🏷️ Browse Genres", 
                  command=self.browse_genres, style='Action.TButton').pack(side=tk.LEFT, padx=(0, 10))
        
        ttk.Button(button_frame, text="🔄 Clear All", 
                  command=self.clear_ratings, style='Action.TButton').pack(side=tk.LEFT)
    
    def create_recommendations_section(self, parent):
        """Create the recommendations display section."""
        # Method selection
        method_frame = ttk.Frame(parent)
        method_frame.pack(fill=tk.X, pady=(0, 15))
        
        ttk.Label(method_frame, text="Recommendation method:", style='Subtitle.TLabel').pack(side=tk.LEFT)
        
        self.method_var = tk.StringVar(value="smart")
        method_combo = ttk.Combobox(method_frame, textvariable=self.method_var, 
                                   values=["Smart (Recommended)", "Content-Based", "Popular Books"],
                                   state="readonly", width=20)
        method_combo.pack(side=tk.RIGHT)
        
        # Recommendations display
        self.rec_display = scrolledtext.ScrolledText(parent, height=25, width=50,
                                                    font=('Arial', 10))
        self.rec_display.pack(fill=tk.BOTH, expand=True)
        
        # Configure text formatting
        self.rec_display.tag_configure("title", font=('Arial', 12, 'bold'), foreground='#2980b9')
        self.rec_display.tag_configure("author", font=('Arial', 10, 'italic'), foreground='#8e44ad')
        self.rec_display.tag_configure("info", font=('Arial', 9), foreground='#7f8c8d')
        self.rec_display.tag_configure("reason", font=('Arial', 9), foreground='#27ae60')
        
        # Show welcome message
        self.show_welcome_message()
    
    def show_welcome_message(self):
        """Display welcome message in recommendations area."""
        welcome = """🎉 Welcome to the Book Recommendation System!

📖 How it works:
1. Select books from the dropdown and rate them
2. The more books you rate, the better your recommendations
3. Click "Get Recommendations" to see personalized suggestions
4. Try different recommendation methods to explore

💡 Tips:
• Rate books from different genres for diverse recommendations
• Rate at least 3-5 books for best results
• Use "Smart" method for the best personalized recommendations

🚀 Ready to discover your next favorite book?
Start by rating some books on the left!"""
        
        self.rec_display.insert(tk.END, welcome)
    
    def load_data(self):
        """Load data and train models in background."""
        def load():
            try:
                self.status_var.set("Loading book database...")
                
                # Load data
                processor = DataProcessor()
                self.books_df, ratings_df = processor.load_sample_data()
                
                self.status_var.set("Training recommendation models...")
                
                # Preprocess
                processed_books = processor.preprocess_books(self.books_df)
                user_item_matrix = processor.create_user_item_matrix(ratings_df)
                book_features = processor.get_book_features(processed_books)
                
                # Train models
                self.hybrid_model = HybridRecommender()
                self.hybrid_model.fit(self.books_df, ratings_df, user_item_matrix, book_features)
                
                self.content_model = ContentBasedFilter()
                self.content_model.fit(self.books_df, book_features)
                
                # Update GUI on main thread
                self.root.after(0, self.on_data_loaded)
                
            except Exception as e:
                self.root.after(0, lambda: self.show_error(f"Failed to load data: {str(e)}"))
        
        Thread(target=load, daemon=True).start()
    
    def on_data_loaded(self):
        """Called when data loading completes."""
        # Populate book dropdown with a diverse selection
        sample_books = self.books_df.sample(n=min(200, len(self.books_df)), random_state=42)
        book_options = []
        
        for _, book in sample_books.iterrows():
            option = f"{book['title']} - {book['author']} ({book['genre']})"
            book_options.append((option, book['book_id']))
        
        book_options.sort()  # Sort alphabetically
        self.book_combo['values'] = [option[0] for option in book_options]
        self.book_options_map = {option[0]: option[1] for option in book_options}
        
        self.is_loading = False
        self.status_var.set(f"✅ Ready! Loaded {len(self.books_df)} books. Start rating to get recommendations!")
    
    def add_rating(self):
        """Add a book rating."""
        if self.is_loading:
            messagebox.showinfo("Please wait", "System is still loading. Please wait a moment.")
            return
        
        if not self.book_var.get():
            messagebox.showwarning("No book selected", "Please select a book first!")
            return
        
        # Get book ID
        book_title = self.book_var.get()
        book_id = self.book_options_map[book_title]
        rating = int(self.rating_var.get())
        
        # Add rating
        self.user_ratings[book_id] = rating
        
        # Update display
        self.update_ratings_display()
        
        # Clear selection
        self.book_var.set("")
        
        # Show success
        book_name = book_title.split(' - ')[0]
        messagebox.showinfo("Rating added!", f"Added {rating}⭐ rating for '{book_name}'")
        
        # Auto-generate recommendations if user has enough ratings
        if len(self.user_ratings) >= 3:
            self.get_recommendations()
    
    def update_ratings_display(self):
        """Update the ratings display."""
        self.ratings_display.delete(1.0, tk.END)
        
        if not self.user_ratings:
            self.ratings_display.insert(tk.END, "No ratings yet.\nRate some books to get started! 📚")
            return
        
        # Show summary
        avg_rating = np.mean(list(self.user_ratings.values()))
        self.ratings_display.insert(tk.END, f"📊 Your Profile ({len(self.user_ratings)} books rated)\n")
        self.ratings_display.insert(tk.END, f"Average rating: {avg_rating:.1f}⭐\n\n")
        
        # Show individual ratings
        sorted_ratings = sorted(self.user_ratings.items(), key=lambda x: x[1], reverse=True)
        
        for book_id, rating in sorted_ratings:
            book_info = self.books_df[self.books_df['book_id'] == book_id].iloc[0]
            stars = "⭐" * rating
            
            self.ratings_display.insert(tk.END, f"{stars} {book_info['title']}\n")
            self.ratings_display.insert(tk.END, f"   by {book_info['author']} ({book_info['genre']})\n\n")
    
    def get_recommendations(self):
        """Generate and display recommendations."""
        if self.is_loading:
            messagebox.showinfo("Please wait", "System is still loading. Please wait a moment.")
            return
        
        if not self.user_ratings:
            messagebox.showinfo("No ratings", "Please rate some books first to get personalized recommendations!")
            return
        
        try:
            method = self.method_var.get()
            
            self.rec_display.delete(1.0, tk.END)
            self.rec_display.insert(tk.END, "🔄 Generating recommendations...\n\n")
            self.root.update()
            
            # Get recommendations based on method
            if method == "Smart (Recommended)":
                if len(self.user_ratings) >= 5:
                    recs = self.content_model.recommend_based_on_profile(self.user_ratings, 8)
                    method_name = "Smart Hybrid"
                else:
                    recs = self.content_model.recommend_based_on_profile(self.user_ratings, 8)
                    method_name = "Content-Based (Smart)"
            elif method == "Content-Based":
                recs = self.content_model.recommend_based_on_profile(self.user_ratings, 8)
                method_name = "Content-Based"
            else:  # Popular Books
                recs = self.content_model._recommend_popular_books(8)
                method_name = "Popular Books"
            
            self.display_recommendations(recs, method_name)
            
        except Exception as e:
            self.show_error(f"Error generating recommendations: {str(e)}")
    
    def display_recommendations(self, recommendations, method_name):
        """Display recommendations in a nice format."""
        self.rec_display.delete(1.0, tk.END)
        
        # Header
        header = f"🎯 {method_name} Recommendations\n"
        header += f"Based on your {len(self.user_ratings)} ratings\n"
        header += "=" * 50 + "\n\n"
        self.rec_display.insert(tk.END, header)
        
        if not recommendations:
            self.rec_display.insert(tk.END, "No recommendations available. Try rating more books!")
            return
        
        # Display each recommendation
        for i, (book_id, score) in enumerate(recommendations, 1):
            book_info = self.books_df[self.books_df['book_id'] == book_id].iloc[0]
            
            # Skip books user has already rated
            if book_id in self.user_ratings:
                continue
            
            # Book title
            title_text = f"{i}. {book_info['title']}\n"
            self.rec_display.insert(tk.END, title_text, "title")
            
            # Author
            author_text = f"by {book_info['author']}\n"
            self.rec_display.insert(tk.END, author_text, "author")
            
            # Details
            details = f"📚 {book_info['genre']} | ⭐ {book_info['avg_rating']:.1f}/5.0 | 🎯 Score: {score:.2f}\n"
            self.rec_display.insert(tk.END, details, "info")
            
            # Reason
            reason = self.get_simple_reason(book_info, score)
            reason_text = f"💡 {reason}\n\n"
            self.rec_display.insert(tk.END, reason_text, "reason")
    
    def get_simple_reason(self, book_info, score):
        """Generate a simple reason for the recommendation."""
        # Check if user likes this genre
        user_genres = []
        for book_id in self.user_ratings.keys():
            genre = self.books_df[self.books_df['book_id'] == book_id].iloc[0]['genre']
            user_genres.append(genre)
        
        if book_info['genre'] in user_genres:
            return f"You seem to enjoy {book_info['genre']} books"
        elif book_info['avg_rating'] >= 4.5:
            return "Highly rated book that readers love"
        elif score > 0.8:
            return "Strong match based on your reading preferences"
        else:
            return "Popular choice among readers with similar tastes"
    
    def browse_genres(self):
        """Open genre browsing window."""
        if self.is_loading:
            messagebox.showinfo("Please wait", "System is still loading. Please wait a moment.")
            return
        
        genre_window = tk.Toplevel(self.root)
        genre_window.title("🏷️ Browse by Genre")
        genre_window.geometry("500x600")
        genre_window.configure(bg='#f8f9fa')
        
        # Genre selection
        frame = ttk.Frame(genre_window, padding="20")
        frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(frame, text="Browse Books by Genre", style='Title.TLabel').pack(pady=(0, 20))
        
        ttk.Label(frame, text="Select a genre:", style='Subtitle.TLabel').pack(anchor=tk.W)
        
        genre_var = tk.StringVar()
        genres = sorted(self.books_df['genre'].unique())
        genre_combo = ttk.Combobox(frame, textvariable=genre_var, values=genres, 
                                  state="readonly", width=30)
        genre_combo.pack(pady=(5, 15))
        
        # Results area
        results_text = scrolledtext.ScrolledText(frame, height=20, font=('Arial', 10))
        results_text.pack(fill=tk.BOTH, expand=True, pady=(0, 15))
        
        def show_genre_books():
            genre = genre_var.get()
            if not genre:
                messagebox.showwarning("No genre", "Please select a genre first!")
                return
            
            genre_books = self.content_model.recommend_by_genre(genre, 10)
            
            results_text.delete(1.0, tk.END)
            results_text.insert(tk.END, f"📚 Best {genre} Books:\n\n")
            
            for i, (book_id, score) in enumerate(genre_books, 1):
                book_info = self.books_df[self.books_df['book_id'] == book_id].iloc[0]
                
                results_text.insert(tk.END, f"{i}. {book_info['title']}\n")
                results_text.insert(tk.END, f"   by {book_info['author']}\n")
                results_text.insert(tk.END, f"   ⭐ {book_info['avg_rating']:.1f}/5.0\n\n")
        
        ttk.Button(frame, text="Show Books", command=show_genre_books, 
                  style='Action.TButton').pack()
    
    def clear_ratings(self):
        """Clear all user ratings."""
        if not self.user_ratings:
            return
        
        if messagebox.askyesno("Clear ratings", "Are you sure you want to clear all your ratings?"):
            self.user_ratings.clear()
            self.update_ratings_display()
            self.show_welcome_message()
    
    def show_error(self, message):
        """Show error message."""
        messagebox.showerror("Error", message)
        self.status_var.set("❌ Error occurred. Please try again.")

def main():
    """Run the simple GUI application."""
    root = tk.Tk()
    app = SimpleBookRecommendationGUI(root)
    
    # Center window
    root.update_idletasks()
    x = (root.winfo_screenwidth() // 2) - (root.winfo_width() // 2)
    y = (root.winfo_screenheight() // 2) - (root.winfo_height() // 2)
    root.geometry(f"+{x}+{y}")
    
    root.mainloop()

if __name__ == "__main__":
    main()