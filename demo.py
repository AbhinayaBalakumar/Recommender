#!/usr/bin/env python3
"""
Quick Demo of the Book Recommendation Engine
"""

import pandas as pd
import numpy as np
from src.data_processor import DataProcessor
from src.hybrid import HybridRecommender

def run_demo():
    print("🚀 Book Recommendation Engine - Quick Demo")
    print("=" * 50)
    
    # Load data
    print("📊 Loading sample data...")
    processor = DataProcessor()
    books_df, ratings_df = processor.load_sample_data()
    
    # Preprocess
    processed_books = processor.preprocess_books(books_df)
    user_item_matrix = processor.create_user_item_matrix(ratings_df)
    book_features = processor.get_book_features(processed_books)
    
    # Train hybrid model
    print("🤖 Training hybrid recommendation model...")
    hybrid_model = HybridRecommender(collaborative_weight=0.7, content_weight=0.3)
    hybrid_model.fit(books_df, ratings_df, user_item_matrix, book_features)
    
    print("✅ Model trained successfully!")
    
    # Demo recommendations for different user types
    demo_users = [1, 100, 500, 1000]
    
    for user_id in demo_users:
        if user_id in user_item_matrix.index:
            print(f"\n👤 User {user_id} Recommendations:")
            print("-" * 30)
            
            # Get user's rating history
            user_ratings = user_item_matrix.loc[user_id]
            rated_books = user_ratings[user_ratings > 0]
            
            print(f"User profile: {len(rated_books)} ratings, avg: {rated_books.mean():.1f}⭐")
            
            # Get recommendations
            recommendations = hybrid_model.recommend_books(user_id, n_recommendations=5)
            explanations = hybrid_model.explain_recommendations(user_id, recommendations)
            
            for i, explanation in enumerate(explanations, 1):
                print(f"\n{i}. 📚 {explanation['title']}")
                print(f"   👤 Author: {explanation['author']}")
                print(f"   🏷️  Genre: {explanation['genre']}")
                print(f"   ⭐ Rating: {explanation['avg_rating']:.1f}/5.0")
                print(f"   🎯 Score: {explanation['hybrid_score']:.3f}")
                print(f"   💡 Why: {explanation['reasons'][0] if explanation['reasons'] else 'Popular choice'}")
    
    # Demonstrate different recommendation approaches
    print(f"\n🔍 Recommendation Approach Comparison for User 1:")
    print("=" * 60)
    
    user_id = 1
    if user_id in user_item_matrix.index:
        # Different hybrid methods
        methods = ['weighted_hybrid', 'switching', 'mixed']
        
        for method in methods:
            print(f"\n📊 {method.replace('_', ' ').title()} Method:")
            recs = hybrid_model.recommend_books(user_id, n_recommendations=3, method=method)
            
            for i, (book_id, score) in enumerate(recs, 1):
                book_info = books_df[books_df['book_id'] == book_id].iloc[0]
                print(f"  {i}. {book_info['title']} (Score: {score:.2f})")
    
    # Show genre-based recommendations
    print(f"\n🏷️  Genre-Based Recommendations:")
    print("-" * 40)
    
    genres = ['Fiction', 'Mystery', 'Sci-Fi', 'Romance']
    for genre in genres:
        print(f"\n{genre} Books:")
        genre_recs = hybrid_model.content_filter.recommend_by_genre(genre, n_recommendations=2)
        
        for i, (book_id, score) in enumerate(genre_recs, 1):
            book_info = books_df[books_df['book_id'] == book_id].iloc[0]
            print(f"  {i}. {book_info['title']} by {book_info['author']} ({score:.2f})")
    
    print(f"\n🎉 Demo completed! The recommendation engine successfully:")
    print("✅ Handles different user types (new users, active users)")
    print("✅ Combines collaborative and content-based filtering")
    print("✅ Provides explainable recommendations")
    print("✅ Offers multiple recommendation strategies")
    print("✅ Supports genre-based and author-based filtering")
    
    print(f"\n💡 To explore more features:")
    print("• Run 'python main.py' for full evaluation")
    print("• Open 'notebooks/recommendation_analysis.ipynb' for interactive analysis")
    print("• Check 'evaluation_report.md' for detailed performance metrics")

if __name__ == "__main__":
    run_demo()