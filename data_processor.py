import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
import re

class DataProcessor:
    """Handles data loading, cleaning, and preprocessing for the recommendation system."""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
        self.genre_encoder = LabelEncoder()
        
    def load_sample_data(self):
        """Generate sample book and rating data for demonstration."""
        np.random.seed(42)
        
        # Sample books data
        books_data = {
            'book_id': range(1, 1001),
            'title': [f'Book {i}' for i in range(1, 1001)],
            'author': [f'Author {np.random.randint(1, 201)}' for _ in range(1000)],
            'genre': np.random.choice(['Fiction', 'Non-Fiction', 'Mystery', 'Romance', 
                                    'Sci-Fi', 'Fantasy', 'Biography', 'History'], 1000),
            'publication_year': np.random.randint(1950, 2024, 1000),
            'avg_rating': np.random.uniform(2.0, 5.0, 1000),
            'num_ratings': np.random.randint(10, 10000, 1000),
            'description': [f'This is a compelling {genre.lower()} book about...' 
                          for genre in np.random.choice(['adventure', 'mystery', 'romance', 'science'], 1000)]
        }
        
        # Sample ratings data
        n_ratings = 50000
        ratings_data = {
            'user_id': np.random.randint(1, 5001, n_ratings),
            'book_id': np.random.randint(1, 1001, n_ratings),
            'rating': np.random.choice([1, 2, 3, 4, 5], n_ratings, p=[0.05, 0.1, 0.2, 0.35, 0.3])
        }
        
        self.books_df = pd.DataFrame(books_data)
        self.ratings_df = pd.DataFrame(ratings_data)
        
        # Remove duplicate user-book pairs
        self.ratings_df = self.ratings_df.drop_duplicates(['user_id', 'book_id'])
        
        return self.books_df, self.ratings_df
    
    def preprocess_books(self, books_df):
        """Preprocess book features for content-based filtering."""
        processed_books = books_df.copy()
        
        # Encode categorical features
        processed_books['genre_encoded'] = self.genre_encoder.fit_transform(processed_books['genre'])
        
        # Normalize numerical features
        numerical_features = ['publication_year', 'avg_rating', 'num_ratings']
        processed_books[numerical_features] = self.scaler.fit_transform(processed_books[numerical_features])
        
        # Process text descriptions
        if 'description' in processed_books.columns:
            tfidf_matrix = self.tfidf.fit_transform(processed_books['description'])
            tfidf_df = pd.DataFrame(tfidf_matrix.toarray(), 
                                  columns=[f'tfidf_{i}' for i in range(tfidf_matrix.shape[1])])
            processed_books = pd.concat([processed_books.reset_index(drop=True), tfidf_df], axis=1)
        
        return processed_books
    
    def create_user_item_matrix(self, ratings_df):
        """Create user-item rating matrix for collaborative filtering."""
        return ratings_df.pivot_table(index='user_id', columns='book_id', values='rating').fillna(0)
    
    def get_book_features(self, processed_books):
        """Extract feature matrix for content-based filtering."""
        feature_columns = ['genre_encoded', 'publication_year', 'avg_rating', 'num_ratings']
        
        # Add TF-IDF features if available
        tfidf_columns = [col for col in processed_books.columns if col.startswith('tfidf_')]
        feature_columns.extend(tfidf_columns)
        
        return processed_books[feature_columns].values