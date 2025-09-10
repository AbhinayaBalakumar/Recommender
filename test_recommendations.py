#!/usr/bin/env python3
"""
Test specific recommendation scenarios
"""

import pandas as pd
import numpy as np
from src.data_processor import DataProcessor
from src.hybrid import HybridRecommender

def test_cold_start_scenario():
    """Test recommendations for new users with different rating patterns."""
    print("🧪 Testing Cold Start Scenarios")
    print("=" * 50)
    
    # Load data
    processor = DataProcessor()
    books_df, ratings_df = processor.load_sample_data()
    
    # Preprocess
    processed_books = processor.preprocess_books(books_df)
    user_item_matrix = processor.create_user_item_matrix(ratings_df)
    book_features = processor.get_book_features(processed_books)
    
    # Train hybrid model
    hybrid_model = HybridRecommender(collaborative_weight=0.6, content_weight=0.4)
    hybrid_model.fit(books_df, ratings_df, user_item_matrix, book_features)
    
    # Test scenarios
    scenarios = [
        {
            'name': 'New User - No Ratings',
            'ratings': {},
            'description': 'Completely new user with no rating history'
        },
        {
            'name': 'New User - Loves Fiction',
            'ratings': {1: 5, 15: 5, 23: 4},  # High ratings for fiction books
            'description': 'New user who loves fiction books'
        },
        {
            'name': 'New User - Mixed Preferences',
            'ratings': {5: 3, 12: 5, 34: 2, 67: 4},  # Mixed ratings
            'description': 'New user with diverse rating patterns'
        }
    ]
    
    for scenario in scenarios:
        print(f"\n📋 Scenario: {scenario['name']}")
        print(f"Description: {scenario['description']}")
        
        if scenario['ratings']:
            print("User's ratings:")
            for book_id, rating in scenario['ratings'].items():
                book_info = books_df[books_df['book_id'] == book_id].iloc[0]
                print(f"  • {book_info['title']} ({book_info['genre']}) - {rating}⭐")
            
            # Get content-based recommendations
            content_recs = hybrid_model.content_filter.recommend_based_on_profile(
                scenario['ratings'], n_recommendations=3
            )
            
            print("\nContent-based recommendations:")
            for i, (book_id, score) in enumerate(content_recs, 1):
                book_info = books_df[books_df['book_id'] == book_id].iloc[0]
                print(f"  {i}. {book_info['title']} ({book_info['genre']}) - Score: {score:.3f}")
        else:
            # Popular books for completely new users
            popular_recs = hybrid_model.content_filter._recommend_popular_books(3)
            print("\nPopular book recommendations:")
            for i, (book_id, score) in enumerate(popular_recs, 1):
                book_info = books_df[books_df['book_id'] == book_id].iloc[0]
                print(f"  {i}. {book_info['title']} ({book_info['genre']}) - Score: {score:.3f}")

def test_genre_recommendations():
    """Test genre-based recommendations."""
    print("\n\n🏷️  Testing Genre-Based Recommendations")
    print("=" * 50)
    
    # Load data
    processor = DataProcessor()
    books_df, ratings_df = processor.load_sample_data()
    
    # Preprocess
    processed_books = processor.preprocess_books(books_df)
    user_item_matrix = processor.create_user_item_matrix(ratings_df)
    book_features = processor.get_book_features(processed_books)
    
    # Train content-based model
    from src.content_based import ContentBasedFilter
    content_model = ContentBasedFilter()
    content_model.fit(books_df, book_features)
    
    # Test different genres
    genres = ['Fiction', 'Mystery', 'Sci-Fi', 'Romance', 'Non-Fiction']
    
    for genre in genres:
        print(f"\n📚 Top {genre} Books:")
        genre_recs = content_model.recommend_by_genre(genre, n_recommendations=3)
        
        for i, (book_id, score) in enumerate(genre_recs, 1):
            book_info = books_df[books_df['book_id'] == book_id].iloc[0]
            print(f"  {i}. {book_info['title']} by {book_info['author']}")
            print(f"     Rating: {book_info['avg_rating']:.1f}⭐ | Score: {score:.2f}")

def test_recommendation_explanations():
    """Test recommendation explanations."""
    print("\n\n💡 Testing Recommendation Explanations")
    print("=" * 50)
    
    # Load data
    processor = DataProcessor()
    books_df, ratings_df = processor.load_sample_data()
    
    # Preprocess
    processed_books = processor.preprocess_books(books_df)
    user_item_matrix = processor.create_user_item_matrix(ratings_df)
    book_features = processor.get_book_features(processed_books)
    
    # Train hybrid model
    hybrid_model = HybridRecommender()
    hybrid_model.fit(books_df, ratings_df, user_item_matrix, book_features)
    
    # Test with a user who has ratings
    test_user = 1
    if test_user in user_item_matrix.index:
        print(f"🔍 Explaining recommendations for User {test_user}")
        
        # Get recommendations
        recommendations = hybrid_model.recommend_books(test_user, n_recommendations=3)
        explanations = hybrid_model.explain_recommendations(test_user, recommendations)
        
        for i, explanation in enumerate(explanations, 1):
            print(f"\n{i}. 📖 {explanation['title']}")
            print(f"   Author: {explanation['author']}")
            print(f"   Genre: {explanation['genre']}")
            print(f"   Rating: {explanation['avg_rating']:.1f}/5.0")
            print(f"   Hybrid Score: {explanation['hybrid_score']:.3f}")
            print(f"   Recommendation Type: {explanation['recommendation_type']}")
            if explanation['reasons']:
                print(f"   Why recommended: {'; '.join(explanation['reasons'])}")

if __name__ == "__main__":
    test_cold_start_scenario()
    test_genre_recommendations()
    test_recommendation_explanations()
    
    print("\n\n🎉 All tests completed successfully!")
    print("\nKey Features Demonstrated:")
    print("✅ Cold start problem handling")
    print("✅ Genre-based recommendations")
    print("✅ Explainable recommendations")
    print("✅ Multiple recommendation strategies")
    print("✅ Content-based and collaborative filtering")
    print("✅ Hybrid approach combining multiple methods")