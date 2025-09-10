import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sklearn.neighbors import NearestNeighbors

class ContentBasedFilter:
    """Implements content-based filtering using book features."""
    
    def __init__(self, similarity_metric='cosine'):
        self.similarity_metric = similarity_metric
        self.book_features = None
        self.books_df = None
        self.similarity_matrix = None
        self.knn_model = None
        
    def fit(self, books_df, book_features):
        """Train the content-based filtering model."""
        self.books_df = books_df
        self.book_features = book_features
        
        # Compute similarity matrix
        if self.similarity_metric == 'cosine':
            self.similarity_matrix = cosine_similarity(book_features)
        elif self.similarity_metric == 'euclidean':
            distances = euclidean_distances(book_features)
            # Convert distances to similarities
            self.similarity_matrix = 1 / (1 + distances)
        
        # Train KNN model for efficient similarity search
        self.knn_model = NearestNeighbors(
            n_neighbors=min(50, len(books_df)), 
            metric='cosine' if self.similarity_metric == 'cosine' else 'euclidean'
        )
        self.knn_model.fit(book_features)
    
    def get_similar_books(self, book_id, n_similar=10):
        """Find books similar to a given book."""
        if book_id not in self.books_df['book_id'].values:
            return []
        
        book_idx = self.books_df[self.books_df['book_id'] == book_id].index[0]
        
        # Get similarity scores for this book
        similarities = self.similarity_matrix[book_idx]
        
        # Get indices of most similar books (excluding the book itself)
        similar_indices = np.argsort(similarities)[::-1][1:n_similar+1]
        
        similar_books = []
        for idx in similar_indices:
            similar_book_id = self.books_df.iloc[idx]['book_id']
            similarity_score = similarities[idx]
            similar_books.append((similar_book_id, similarity_score))
        
        return similar_books
    
    def recommend_based_on_profile(self, user_ratings, n_recommendations=10):
        """Recommend books based on user's rating profile."""
        if len(user_ratings) == 0:
            return self._recommend_popular_books(n_recommendations)
        
        # Create user profile by averaging features of liked books
        user_profile = self._create_user_profile(user_ratings)
        
        # Find books similar to user profile
        similarities = cosine_similarity([user_profile], self.book_features)[0]
        
        # Get book IDs that user hasn't rated
        rated_book_ids = set(user_ratings.keys())
        all_book_ids = set(self.books_df['book_id'].values)
        unrated_book_ids = all_book_ids - rated_book_ids
        
        # Get recommendations
        recommendations = []
        for book_id in unrated_book_ids:
            book_idx = self.books_df[self.books_df['book_id'] == book_id].index[0]
            similarity_score = similarities[book_idx]
            recommendations.append((book_id, similarity_score))
        
        # Sort by similarity and return top N
        recommendations.sort(key=lambda x: x[1], reverse=True)
        return recommendations[:n_recommendations]
    
    def _create_user_profile(self, user_ratings, rating_threshold=4):
        """Create user profile from their ratings."""
        # Get features of books the user liked (rating >= threshold)
        liked_books = [book_id for book_id, rating in user_ratings.items() 
                      if rating >= rating_threshold]
        
        if not liked_books:
            # If no highly rated books, use all rated books with weights
            weighted_features = []
            total_weight = 0
            
            for book_id, rating in user_ratings.items():
                book_idx = self.books_df[self.books_df['book_id'] == book_id].index[0]
                weight = rating / 5.0  # Normalize rating to [0, 1]
                weighted_features.append(self.book_features[book_idx] * weight)
                total_weight += weight
            
            if total_weight > 0:
                user_profile = np.sum(weighted_features, axis=0) / total_weight
            else:
                user_profile = np.mean(self.book_features, axis=0)
        else:
            # Average features of liked books
            liked_indices = []
            for book_id in liked_books:
                book_idx = self.books_df[self.books_df['book_id'] == book_id].index[0]
                liked_indices.append(book_idx)
            
            user_profile = np.mean(self.book_features[liked_indices], axis=0)
        
        return user_profile
    
    def recommend_by_genre(self, preferred_genres, n_recommendations=10):
        """Recommend books based on preferred genres."""
        if not isinstance(preferred_genres, list):
            preferred_genres = [preferred_genres]
        
        # Filter books by preferred genres
        genre_books = self.books_df[self.books_df['genre'].isin(preferred_genres)]
        
        if len(genre_books) == 0:
            return self._recommend_popular_books(n_recommendations)
        
        # Sort by average rating and number of ratings
        genre_books = genre_books.copy()
        genre_books['score'] = (genre_books['avg_rating'] * 0.7 + 
                               np.log1p(genre_books['num_ratings']) * 0.3)
        
        top_books = genre_books.nlargest(n_recommendations, 'score')
        
        recommendations = [(row['book_id'], row['score']) 
                          for _, row in top_books.iterrows()]
        
        return recommendations
    
    def recommend_by_author(self, preferred_authors, n_recommendations=10):
        """Recommend books based on preferred authors."""
        if not isinstance(preferred_authors, list):
            preferred_authors = [preferred_authors]
        
        # Filter books by preferred authors
        author_books = self.books_df[self.books_df['author'].isin(preferred_authors)]
        
        if len(author_books) == 0:
            return []
        
        # Sort by average rating
        top_books = author_books.nlargest(n_recommendations, 'avg_rating')
        
        recommendations = [(row['book_id'], row['avg_rating']) 
                          for _, row in top_books.iterrows()]
        
        return recommendations
    
    def _recommend_popular_books(self, n_recommendations):
        """Recommend popular books as fallback."""
        # Calculate popularity score combining rating and number of ratings
        books_copy = self.books_df.copy()
        books_copy['popularity_score'] = (books_copy['avg_rating'] * 0.6 + 
                                        np.log1p(books_copy['num_ratings']) * 0.4)
        
        popular_books = books_copy.nlargest(n_recommendations, 'popularity_score')
        
        recommendations = [(row['book_id'], row['popularity_score']) 
                          for _, row in popular_books.iterrows()]
        
        return recommendations
    
    def explain_recommendation(self, book_id, user_ratings=None):
        """Provide explanation for why a book was recommended."""
        book_info = self.books_df[self.books_df['book_id'] == book_id].iloc[0]
        
        explanation = {
            'title': book_info['title'],
            'author': book_info['author'],
            'genre': book_info['genre'],
            'avg_rating': book_info['avg_rating'],
            'reasons': []
        }
        
        if user_ratings:
            # Find similar books the user liked
            similar_books = self.get_similar_books(book_id, n_similar=5)
            liked_similar = []
            
            for similar_book_id, similarity in similar_books:
                if similar_book_id in user_ratings and user_ratings[similar_book_id] >= 4:
                    similar_book_info = self.books_df[self.books_df['book_id'] == similar_book_id].iloc[0]
                    liked_similar.append(similar_book_info['title'])
            
            if liked_similar:
                explanation['reasons'].append(f"Similar to books you liked: {', '.join(liked_similar[:3])}")
        
        explanation['reasons'].append(f"Genre: {book_info['genre']}")
        explanation['reasons'].append(f"High rating: {book_info['avg_rating']:.1f}/5.0")
        
        return explanation