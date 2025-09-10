import numpy as np
import pandas as pd
from .collaborative import CollaborativeFilter
from .content_based import ContentBasedFilter

class HybridRecommender:
    """Combines collaborative and content-based filtering for better recommendations."""
    
    def __init__(self, collaborative_weight=0.6, content_weight=0.4):
        self.collaborative_weight = collaborative_weight
        self.content_weight = content_weight
        self.collaborative_filter = None
        self.content_filter = None
        self.books_df = None
        self.ratings_df = None
        
    def fit(self, books_df, ratings_df, user_item_matrix, book_features):
        """Train both collaborative and content-based models."""
        self.books_df = books_df
        self.ratings_df = ratings_df
        
        # Train collaborative filtering models
        self.collaborative_models = {
            'user_based': CollaborativeFilter('user_based'),
            'item_based': CollaborativeFilter('item_based'),
            'matrix_factorization': CollaborativeFilter('matrix_factorization')
        }
        
        for model in self.collaborative_models.values():
            model.fit(ratings_df, user_item_matrix)
        
        # Train content-based model
        self.content_filter = ContentBasedFilter()
        self.content_filter.fit(books_df, book_features)
    
    def predict_rating(self, user_id, book_id, method='weighted_average'):
        """Predict rating using hybrid approach."""
        # Get predictions from different models
        predictions = {}
        
        # Collaborative filtering predictions
        for name, model in self.collaborative_models.items():
            if name == 'user_based':
                pred = model.predict_user_based(user_id, book_id)
            elif name == 'item_based':
                pred = model.predict_item_based(user_id, book_id)
            elif name == 'matrix_factorization':
                pred = model.predict_svd(user_id, book_id)
            predictions[f'collaborative_{name}'] = pred
        
        # Content-based prediction (using user profile if available)
        user_ratings = self._get_user_ratings(user_id)
        if user_ratings:
            content_recs = self.content_filter.recommend_based_on_profile(user_ratings, n_recommendations=1000)
            content_pred = 3.0  # Default
            for rec_book_id, score in content_recs:
                if rec_book_id == book_id:
                    content_pred = min(5.0, max(1.0, score * 5))  # Scale to 1-5
                    break
        else:
            content_pred = 3.0
        
        predictions['content_based'] = content_pred
        
        # Combine predictions
        if method == 'weighted_average':
            # Average collaborative predictions
            collab_pred = np.mean([predictions[k] for k in predictions if k.startswith('collaborative')])
            final_pred = (collab_pred * self.collaborative_weight + 
                         content_pred * self.content_weight)
        elif method == 'switching':
            # Use collaborative if user has enough ratings, otherwise content-based
            if len(user_ratings) >= 10:
                final_pred = np.mean([predictions[k] for k in predictions if k.startswith('collaborative')])
            else:
                final_pred = content_pred
        elif method == 'mixed':
            # Combine top recommendations from both approaches
            final_pred = max(predictions['collaborative_matrix_factorization'], content_pred)
        
        return max(1.0, min(5.0, final_pred))
    
    def recommend_books(self, user_id, n_recommendations=10, method='weighted_hybrid'):
        """Generate hybrid recommendations."""
        user_ratings = self._get_user_ratings(user_id)
        
        if method == 'weighted_hybrid':
            return self._weighted_hybrid_recommendations(user_id, n_recommendations)
        elif method == 'switching':
            return self._switching_recommendations(user_id, n_recommendations)
        elif method == 'mixed':
            return self._mixed_recommendations(user_id, n_recommendations)
        else:
            return self._weighted_hybrid_recommendations(user_id, n_recommendations)
    
    def _weighted_hybrid_recommendations(self, user_id, n_recommendations):
        """Combine recommendations using weighted scores."""
        # Get collaborative recommendations
        collab_recs = {}
        for name, model in self.collaborative_models.items():
            recs = model.recommend_books(user_id, n_recommendations * 2)
            for book_id, score in recs:
                if book_id not in collab_recs:
                    collab_recs[book_id] = []
                collab_recs[book_id].append(score)
        
        # Average collaborative scores
        for book_id in collab_recs:
            collab_recs[book_id] = np.mean(collab_recs[book_id])
        
        # Get content-based recommendations
        user_ratings = self._get_user_ratings(user_id)
        content_recs = {}
        
        if user_ratings:
            content_recommendations = self.content_filter.recommend_based_on_profile(
                user_ratings, n_recommendations * 2
            )
            for book_id, score in content_recommendations:
                content_recs[book_id] = score
        
        # Combine scores
        all_books = set(collab_recs.keys()) | set(content_recs.keys())
        hybrid_scores = []
        
        for book_id in all_books:
            collab_score = collab_recs.get(book_id, 3.0)
            content_score = content_recs.get(book_id, 0.5)  # Normalize content score
            
            # Weighted combination
            hybrid_score = (collab_score * self.collaborative_weight + 
                           content_score * 5 * self.content_weight)  # Scale content score
            
            hybrid_scores.append((book_id, hybrid_score))
        
        # Sort and return top N
        hybrid_scores.sort(key=lambda x: x[1], reverse=True)
        return hybrid_scores[:n_recommendations]
    
    def _switching_recommendations(self, user_id, n_recommendations):
        """Switch between collaborative and content-based based on user data."""
        user_ratings = self._get_user_ratings(user_id)
        
        # Use collaborative if user has enough ratings
        if len(user_ratings) >= 10:
            # Use matrix factorization for users with many ratings
            model = self.collaborative_models['matrix_factorization']
            return model.recommend_books(user_id, n_recommendations)
        else:
            # Use content-based for new users
            if user_ratings:
                return self.content_filter.recommend_based_on_profile(user_ratings, n_recommendations)
            else:
                # For completely new users, recommend popular books
                return self.content_filter._recommend_popular_books(n_recommendations)
    
    def _mixed_recommendations(self, user_id, n_recommendations):
        """Mix recommendations from both approaches."""
        # Get half recommendations from collaborative filtering
        collab_n = n_recommendations // 2
        content_n = n_recommendations - collab_n
        
        # Get collaborative recommendations
        model = self.collaborative_models['matrix_factorization']
        collab_recs = model.recommend_books(user_id, collab_n)
        
        # Get content-based recommendations
        user_ratings = self._get_user_ratings(user_id)
        if user_ratings:
            content_recs = self.content_filter.recommend_based_on_profile(user_ratings, content_n * 2)
            
            # Filter out books already recommended by collaborative filtering
            collab_book_ids = {book_id for book_id, _ in collab_recs}
            content_recs = [(book_id, score) for book_id, score in content_recs 
                           if book_id not in collab_book_ids][:content_n]
        else:
            content_recs = self.content_filter._recommend_popular_books(content_n)
        
        # Combine recommendations
        mixed_recs = collab_recs + content_recs
        return mixed_recs
    
    def _get_user_ratings(self, user_id):
        """Get user's rating history."""
        user_ratings_df = self.ratings_df[self.ratings_df['user_id'] == user_id]
        return dict(zip(user_ratings_df['book_id'], user_ratings_df['rating']))
    
    def explain_recommendations(self, user_id, recommendations):
        """Provide explanations for recommendations."""
        explanations = []
        user_ratings = self._get_user_ratings(user_id)
        
        for book_id, score in recommendations:
            explanation = self.content_filter.explain_recommendation(book_id, user_ratings)
            explanation['hybrid_score'] = score
            explanation['recommendation_type'] = self._get_recommendation_type(user_id, book_id)
            explanations.append(explanation)
        
        return explanations
    
    def _get_recommendation_type(self, user_id, book_id):
        """Determine primary reason for recommendation."""
        user_ratings = self._get_user_ratings(user_id)
        
        # Check if it's based on similar users
        similar_books = self.content_filter.get_similar_books(book_id, n_similar=5)
        user_liked_similar = any(sim_book_id in user_ratings and user_ratings[sim_book_id] >= 4 
                                for sim_book_id, _ in similar_books)
        
        if len(user_ratings) >= 10 and user_liked_similar:
            return "collaborative_and_content"
        elif len(user_ratings) >= 10:
            return "collaborative"
        elif user_liked_similar:
            return "content_based"
        else:
            return "popularity_based"
    
    def get_diversity_score(self, recommendations):
        """Calculate diversity of recommendations."""
        if len(recommendations) < 2:
            return 0.0
        
        book_ids = [book_id for book_id, _ in recommendations]
        book_features = []
        
        for book_id in book_ids:
            book_idx = self.books_df[self.books_df['book_id'] == book_id].index[0]
            book_features.append(self.content_filter.book_features[book_idx])
        
        # Calculate average pairwise distance
        from sklearn.metrics.pairwise import euclidean_distances
        distances = euclidean_distances(book_features)
        
        # Get upper triangle (excluding diagonal)
        n = len(book_features)
        total_distance = 0
        count = 0
        
        for i in range(n):
            for j in range(i + 1, n):
                total_distance += distances[i][j]
                count += 1
        
        return total_distance / count if count > 0 else 0.0