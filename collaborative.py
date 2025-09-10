import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler

class CollaborativeFilter:
    """Implements collaborative filtering using user-based and item-based approaches."""
    
    def __init__(self, method='user_based'):
        self.method = method
        self.user_similarity = None
        self.item_similarity = None
        self.user_item_matrix = None
        self.svd_model = None
        
    def fit(self, ratings_df, user_item_matrix):
        """Train the collaborative filtering model."""
        self.user_item_matrix = user_item_matrix
        
        if self.method == 'user_based':
            self._compute_user_similarity()
        elif self.method == 'item_based':
            self._compute_item_similarity()
        elif self.method == 'matrix_factorization':
            self._train_svd(ratings_df)
    
    def _compute_user_similarity(self):
        """Compute user-user similarity matrix."""
        # Convert to sparse matrix for efficiency
        sparse_matrix = csr_matrix(self.user_item_matrix.values)
        self.user_similarity = cosine_similarity(sparse_matrix)
        
    def _compute_item_similarity(self):
        """Compute item-item similarity matrix."""
        # Transpose for item-item similarity
        sparse_matrix = csr_matrix(self.user_item_matrix.T.values)
        self.item_similarity = cosine_similarity(sparse_matrix)
    
    def _train_svd(self, ratings_df):
        """Train SVD model using scikit-learn."""
        # Use TruncatedSVD for matrix factorization
        self.svd_model = TruncatedSVD(n_components=50, random_state=42)
        
        # Fit on the user-item matrix
        self.svd_model.fit(self.user_item_matrix.values)
        
        # Store user and item factors
        self.user_factors = self.svd_model.transform(self.user_item_matrix.values)
        self.item_factors = self.svd_model.components_.T
    
    def predict_user_based(self, user_id, book_id, k=50):
        """Predict rating using user-based collaborative filtering."""
        if user_id not in self.user_item_matrix.index:
            return 3.0  # Default rating
            
        user_idx = self.user_item_matrix.index.get_loc(user_id)
        
        if book_id not in self.user_item_matrix.columns:
            return 3.0
            
        book_idx = self.user_item_matrix.columns.get_loc(book_id)
        
        # Find k most similar users who rated this book
        user_similarities = self.user_similarity[user_idx]
        book_ratings = self.user_item_matrix.iloc[:, book_idx]
        
        # Get users who rated this book
        rated_users = book_ratings[book_ratings > 0].index
        
        if len(rated_users) == 0:
            return 3.0
        
        # Get similarities for users who rated the book
        similar_users_idx = [self.user_item_matrix.index.get_loc(u) for u in rated_users]
        similarities = user_similarities[similar_users_idx]
        ratings = book_ratings[rated_users].values
        
        # Sort by similarity and take top k
        top_k_idx = np.argsort(similarities)[-k:]
        top_similarities = similarities[top_k_idx]
        top_ratings = ratings[top_k_idx]
        
        # Weighted average
        if np.sum(np.abs(top_similarities)) == 0:
            return 3.0
        
        prediction = np.sum(top_similarities * top_ratings) / np.sum(np.abs(top_similarities))
        return max(1, min(5, prediction))
    
    def predict_item_based(self, user_id, book_id, k=50):
        """Predict rating using item-based collaborative filtering."""
        if user_id not in self.user_item_matrix.index:
            return 3.0
            
        if book_id not in self.user_item_matrix.columns:
            return 3.0
            
        user_ratings = self.user_item_matrix.loc[user_id]
        book_idx = self.user_item_matrix.columns.get_loc(book_id)
        
        # Find books rated by this user
        rated_books = user_ratings[user_ratings > 0]
        
        if len(rated_books) == 0:
            return 3.0
        
        # Get similarities for rated books
        rated_books_idx = [self.user_item_matrix.columns.get_loc(b) for b in rated_books.index]
        similarities = self.item_similarity[book_idx][rated_books_idx]
        ratings = rated_books.values
        
        # Sort by similarity and take top k
        top_k_idx = np.argsort(similarities)[-k:]
        top_similarities = similarities[top_k_idx]
        top_ratings = ratings[top_k_idx]
        
        # Weighted average
        if np.sum(np.abs(top_similarities)) == 0:
            return 3.0
        
        prediction = np.sum(top_similarities * top_ratings) / np.sum(np.abs(top_similarities))
        return max(1, min(5, prediction))
    
    def predict_svd(self, user_id, book_id):
        """Predict rating using matrix factorization (SVD)."""
        if self.svd_model is None:
            return 3.0
        
        try:
            user_idx = self.user_item_matrix.index.get_loc(user_id)
            book_idx = self.user_item_matrix.columns.get_loc(book_id)
            
            # Predict using dot product of user and item factors
            prediction = np.dot(self.user_factors[user_idx], self.item_factors[book_idx])
            
            # Scale prediction to rating range [1, 5]
            prediction = max(1, min(5, prediction + 3))  # Add bias
            return prediction
        except (KeyError, IndexError):
            return 3.0
    
    def recommend_books(self, user_id, n_recommendations=10, exclude_rated=True):
        """Generate book recommendations for a user."""
        if user_id not in self.user_item_matrix.index:
            # For new users, recommend popular books
            return self._recommend_popular_books(n_recommendations)
        
        user_ratings = self.user_item_matrix.loc[user_id]
        unrated_books = user_ratings[user_ratings == 0].index
        
        if not exclude_rated:
            unrated_books = self.user_item_matrix.columns
        
        predictions = []
        for book_id in unrated_books:
            if self.method == 'user_based':
                pred = self.predict_user_based(user_id, book_id)
            elif self.method == 'item_based':
                pred = self.predict_item_based(user_id, book_id)
            elif self.method == 'matrix_factorization':
                pred = self.predict_svd(user_id, book_id)
            
            predictions.append((book_id, pred))
        
        # Sort by predicted rating and return top N
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n_recommendations]
    
    def _recommend_popular_books(self, n_recommendations):
        """Recommend popular books for new users."""
        # Calculate average ratings for each book
        book_avg_ratings = self.user_item_matrix.mean(axis=0)
        book_avg_ratings = book_avg_ratings[book_avg_ratings > 0]
        
        # Sort by average rating
        popular_books = book_avg_ratings.sort_values(ascending=False)
        
        recommendations = [(book_id, rating) for book_id, rating in popular_books.head(n_recommendations).items()]
        return recommendations