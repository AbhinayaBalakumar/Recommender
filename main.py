#!/usr/bin/env python3
"""
Book Recommendation Engine
A comprehensive recommendation system using collaborative filtering, content-based filtering, and hybrid approaches.
"""

import pandas as pd
import numpy as np
from src.data_processor import DataProcessor
from src.collaborative import CollaborativeFilter
from src.content_based import ContentBasedFilter
from src.hybrid import HybridRecommender
from src.evaluator import RecommenderEvaluator

def main():
    print("🚀 Book Recommendation Engine")
    print("=" * 50)
    
    # Initialize data processor
    print("📊 Loading and preprocessing data...")
    processor = DataProcessor()
    books_df, ratings_df = processor.load_sample_data()
    
    print(f"📚 Loaded {len(books_df)} books and {len(ratings_df)} ratings")
    print(f"👥 {ratings_df['user_id'].nunique()} unique users")
    
    # Preprocess data
    processed_books = processor.preprocess_books(books_df)
    user_item_matrix = processor.create_user_item_matrix(ratings_df)
    book_features = processor.get_book_features(processed_books)
    
    print("✅ Data preprocessing completed")
    
    # Split data for evaluation
    evaluator = RecommenderEvaluator()
    train_ratings, test_ratings = evaluator.train_test_split_ratings(ratings_df)
    
    # Create test user dictionary for evaluation
    test_users = {}
    for _, row in test_ratings.iterrows():
        user_id = row['user_id']
        if user_id not in test_users:
            test_users[user_id] = {}
        test_users[user_id][row['book_id']] = row['rating']
    
    print(f"📈 Split data: {len(train_ratings)} training, {len(test_ratings)} test ratings")
    
    # Train models
    print("\n🤖 Training recommendation models...")
    
    # Collaborative Filtering Models
    print("  • User-based Collaborative Filtering...")
    user_based_cf = CollaborativeFilter('user_based')
    user_based_cf.fit(train_ratings, user_item_matrix)
    
    print("  • Item-based Collaborative Filtering...")
    item_based_cf = CollaborativeFilter('item_based')
    item_based_cf.fit(train_ratings, user_item_matrix)
    
    print("  • Matrix Factorization (SVD)...")
    svd_cf = CollaborativeFilter('matrix_factorization')
    svd_cf.fit(train_ratings, user_item_matrix)
    
    # Content-Based Filtering
    print("  • Content-based Filtering...")
    content_filter = ContentBasedFilter()
    content_filter.fit(books_df, book_features)
    
    # Hybrid Recommender
    print("  • Hybrid Recommender...")
    hybrid_recommender = HybridRecommender(collaborative_weight=0.7, content_weight=0.3)
    hybrid_recommender.fit(books_df, train_ratings, user_item_matrix, book_features)
    
    print("✅ All models trained successfully")
    
    # Evaluate models
    print("\n📊 Evaluating model performance...")
    
    models = {
        'User-Based CF': (user_based_cf, 'collaborative'),
        'Item-Based CF': (item_based_cf, 'collaborative'),
        'Matrix Factorization': (svd_cf, 'collaborative'),
        'Content-Based': (content_filter, 'content'),
        'Hybrid': (hybrid_recommender, 'hybrid')
    }
    
    # Take a sample of test users for faster evaluation
    sample_test_users = dict(list(test_users.items())[:100])
    
    results = evaluator.compare_models(models, test_ratings.head(1000), sample_test_users, k=10)
    
    # Display results
    print("\n📈 Evaluation Results:")
    print("=" * 80)
    
    for model_name, metrics in results.items():
        print(f"\n{model_name}:")
        print(f"  RMSE: {metrics['rmse']:.3f}")
        print(f"  MAE: {metrics['mae']:.3f}")
        print(f"  Precision@10: {metrics['precision']:.3f}")
        print(f"  Recall@10: {metrics['recall']:.3f}")
        print(f"  F1-Score: {metrics['f1_score']:.3f}")
        print(f"  NDCG: {metrics['ndcg']:.3f}")
        print(f"  Coverage: {metrics['coverage']:.3f}")
        print(f"  Diversity: {metrics['diversity']:.3f}")
    
    # Generate recommendations for sample users
    print("\n🎯 Sample Recommendations:")
    print("=" * 50)
    
    sample_users = [1, 100, 500, 1000, 2000]
    
    for user_id in sample_users:
        if user_id in user_item_matrix.index:
            print(f"\n👤 User {user_id} Recommendations (Hybrid Model):")
            
            recommendations = hybrid_recommender.recommend_books(user_id, n_recommendations=5)
            explanations = hybrid_recommender.explain_recommendations(user_id, recommendations)
            
            for i, (explanation) in enumerate(explanations, 1):
                print(f"  {i}. {explanation['title']} by {explanation['author']}")
                print(f"     Genre: {explanation['genre']} | Rating: {explanation['avg_rating']:.1f}/5.0")
                print(f"     Score: {explanation['hybrid_score']:.3f}")
                print(f"     Type: {explanation['recommendation_type']}")
                if explanation['reasons']:
                    print(f"     Reasons: {'; '.join(explanation['reasons'][:2])}")
                print()
    
    # Demonstrate different recommendation approaches
    print("\n🔍 Recommendation Approach Comparison:")
    print("=" * 50)
    
    user_id = 1
    if user_id in user_item_matrix.index:
        print(f"Recommendations for User {user_id}:\n")
        
        # Collaborative filtering
        collab_recs = svd_cf.recommend_books(user_id, n_recommendations=3)
        print("📊 Collaborative Filtering (Top 3):")
        for i, (book_id, score) in enumerate(collab_recs, 1):
            book_info = books_df[books_df['book_id'] == book_id].iloc[0]
            print(f"  {i}. {book_info['title']} (Score: {score:.2f})")
        
        # Content-based filtering
        user_ratings = hybrid_recommender._get_user_ratings(user_id)
        if user_ratings:
            content_recs = content_filter.recommend_based_on_profile(user_ratings, n_recommendations=3)
            print("\n📚 Content-Based Filtering (Top 3):")
            for i, (book_id, score) in enumerate(content_recs, 1):
                book_info = books_df[books_df['book_id'] == book_id].iloc[0]
                print(f"  {i}. {book_info['title']} (Score: {score:.3f})")
        
        # Hybrid approach
        hybrid_recs = hybrid_recommender.recommend_books(user_id, n_recommendations=3)
        print("\n🔄 Hybrid Approach (Top 3):")
        for i, (book_id, score) in enumerate(hybrid_recs, 1):
            book_info = books_df[books_df['book_id'] == book_id].iloc[0]
            print(f"  {i}. {book_info['title']} (Score: {score:.2f})")
    
    # Generate evaluation report
    print("\n📋 Generating detailed evaluation report...")
    report = evaluator.generate_report()
    
    # Save report to file
    with open('evaluation_report.md', 'w') as f:
        f.write(report)
    
    print("✅ Evaluation report saved to 'evaluation_report.md'")
    
    # Plot comparison (optional - requires matplotlib)
    try:
        print("\n📊 Generating performance comparison plot...")
        evaluator.plot_comparison('model_comparison.png')
        print("✅ Performance plot saved to 'model_comparison.png'")
    except Exception as e:
        print(f"⚠️  Could not generate plot: {e}")
    
    print("\n🎉 Recommendation engine evaluation completed!")
    print("\nKey Takeaways:")
    print("• Hybrid approaches typically provide the best balance of accuracy and coverage")
    print("• Collaborative filtering works well for users with sufficient rating history")
    print("• Content-based filtering helps with new users and provides explainable recommendations")
    print("• Consider business requirements when choosing between accuracy and diversity")

if __name__ == "__main__":
    main()