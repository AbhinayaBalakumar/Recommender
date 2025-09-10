import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns

class RecommenderEvaluator:
    """Evaluates recommendation system performance using various metrics."""
    
    def __init__(self):
        self.results = {}
        
    def train_test_split_ratings(self, ratings_df, test_size=0.2, random_state=42):
        """Split ratings data into train and test sets."""
        return train_test_split(ratings_df, test_size=test_size, random_state=random_state)
    
    def evaluate_rating_prediction(self, model, test_ratings, model_type='hybrid'):
        """Evaluate rating prediction accuracy."""
        predictions = []
        actuals = []
        
        for _, row in test_ratings.iterrows():
            user_id = row['user_id']
            book_id = row['book_id']
            actual_rating = row['rating']
            
            if model_type == 'hybrid':
                predicted_rating = model.predict_rating(user_id, book_id)
            elif model_type == 'collaborative':
                if hasattr(model, 'predict_svd'):
                    predicted_rating = model.predict_svd(user_id, book_id)
                else:
                    predicted_rating = model.predict_user_based(user_id, book_id)
            else:
                predicted_rating = 3.0  # Default for content-based
            
            predictions.append(predicted_rating)
            actuals.append(actual_rating)
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(actuals, predictions))
        mae = mean_absolute_error(actuals, predictions)
        
        return {
            'rmse': rmse,
            'mae': mae,
            'predictions': predictions,
            'actuals': actuals
        }
    
    def evaluate_recommendation_quality(self, model, test_users, k=10, model_type='hybrid'):
        """Evaluate recommendation quality using precision, recall, and other metrics."""
        precisions = []
        recalls = []
        f1_scores = []
        ndcg_scores = []
        
        for user_id in test_users:
            # Get user's actual high-rated books (rating >= 4)
            user_test_ratings = test_users[user_id]
            relevant_books = [book_id for book_id, rating in user_test_ratings.items() if rating >= 4]
            
            if len(relevant_books) == 0:
                continue
            
            # Get recommendations
            if model_type == 'hybrid':
                recommendations = model.recommend_books(user_id, n_recommendations=k)
            elif model_type == 'content':
                # For content-based, we need user ratings
                user_ratings_dict = {book_id: rating for book_id, rating in user_test_ratings.items()}
                if user_ratings_dict:
                    recommendations = model.recommend_based_on_profile(user_ratings_dict, n_recommendations=k)
                else:
                    recommendations = model._recommend_popular_books(k)
            else:
                recommendations = model.recommend_books(user_id, n_recommendations=k)
            
            recommended_books = [book_id for book_id, _ in recommendations]
            
            # Calculate precision and recall
            relevant_recommended = set(relevant_books) & set(recommended_books)
            
            precision = len(relevant_recommended) / len(recommended_books) if recommended_books else 0
            recall = len(relevant_recommended) / len(relevant_books) if relevant_books else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            precisions.append(precision)
            recalls.append(recall)
            f1_scores.append(f1)
            
            # Calculate NDCG
            ndcg = self._calculate_ndcg(recommendations, relevant_books, k)
            ndcg_scores.append(ndcg)
        
        return {
            'precision': np.mean(precisions),
            'recall': np.mean(recalls),
            'f1_score': np.mean(f1_scores),
            'ndcg': np.mean(ndcg_scores),
            'coverage': self._calculate_coverage(model, test_users, k, model_type)
        }
    
    def _calculate_ndcg(self, recommendations, relevant_books, k):
        """Calculate Normalized Discounted Cumulative Gain."""
        dcg = 0
        for i, (book_id, score) in enumerate(recommendations[:k]):
            if book_id in relevant_books:
                dcg += 1 / np.log2(i + 2)  # +2 because log2(1) = 0
        
        # Ideal DCG (if all relevant books were at the top)
        idcg = sum(1 / np.log2(i + 2) for i in range(min(len(relevant_books), k)))
        
        return dcg / idcg if idcg > 0 else 0
    
    def _calculate_coverage(self, model, test_users, k, model_type):
        """Calculate catalog coverage (percentage of items recommended)."""
        all_recommended = set()
        
        for user_id in test_users:
            if model_type == 'hybrid':
                recommendations = model.recommend_books(user_id, n_recommendations=k)
            elif model_type == 'content':
                # For content-based, we need user ratings
                user_ratings_dict = test_users[user_id]
                if user_ratings_dict:
                    recommendations = model.recommend_based_on_profile(user_ratings_dict, n_recommendations=k)
                else:
                    recommendations = model._recommend_popular_books(k)
            else:
                recommendations = model.recommend_books(user_id, n_recommendations=k)
            
            recommended_books = [book_id for book_id, _ in recommendations]
            all_recommended.update(recommended_books)
        
        total_books = len(model.books_df) if hasattr(model, 'books_df') else 1000
        return len(all_recommended) / total_books
    
    def evaluate_diversity(self, model, test_users, k=10, model_type='hybrid'):
        """Evaluate diversity of recommendations."""
        diversity_scores = []
        
        for user_id in test_users:
            if model_type == 'hybrid':
                recommendations = model.recommend_books(user_id, n_recommendations=k)
                diversity = model.get_diversity_score(recommendations)
            elif model_type == 'content':
                # For content-based, we need user ratings
                user_ratings_dict = test_users[user_id]
                if user_ratings_dict:
                    recommendations = model.recommend_based_on_profile(user_ratings_dict, n_recommendations=k)
                else:
                    recommendations = model._recommend_popular_books(k)
                diversity = self._simple_diversity_score(recommendations, model)
            else:
                # Simple diversity calculation for non-hybrid models
                recommendations = model.recommend_books(user_id, n_recommendations=k)
                diversity = self._simple_diversity_score(recommendations, model)
            
            diversity_scores.append(diversity)
        
        return np.mean(diversity_scores)
    
    def _simple_diversity_score(self, recommendations, model):
        """Simple diversity calculation based on genre distribution."""
        if not hasattr(model, 'books_df'):
            return 0.5  # Default diversity
        
        book_ids = [book_id for book_id, _ in recommendations]
        genres = []
        
        for book_id in book_ids:
            book_info = model.books_df[model.books_df['book_id'] == book_id]
            if not book_info.empty:
                genres.append(book_info.iloc[0]['genre'])
        
        # Calculate genre diversity (number of unique genres / total recommendations)
        unique_genres = len(set(genres))
        return unique_genres / len(recommendations) if recommendations else 0
    
    def compare_models(self, models, test_ratings, test_users, k=10):
        """Compare multiple recommendation models."""
        results = {}
        
        for model_name, (model, model_type) in models.items():
            print(f"Evaluating {model_name}...")
            
            # Rating prediction evaluation
            rating_results = self.evaluate_rating_prediction(model, test_ratings, model_type)
            
            # Recommendation quality evaluation
            rec_results = self.evaluate_recommendation_quality(model, test_users, k, model_type)
            
            # Diversity evaluation
            diversity = self.evaluate_diversity(model, test_users, k, model_type)
            
            results[model_name] = {
                'rmse': rating_results['rmse'],
                'mae': rating_results['mae'],
                'precision': rec_results['precision'],
                'recall': rec_results['recall'],
                'f1_score': rec_results['f1_score'],
                'ndcg': rec_results['ndcg'],
                'coverage': rec_results['coverage'],
                'diversity': diversity
            }
        
        self.results = results
        return results
    
    def plot_comparison(self, save_path=None):
        """Plot comparison of different models."""
        if not self.results:
            print("No results to plot. Run compare_models first.")
            return
        
        metrics = ['rmse', 'mae', 'precision', 'recall', 'f1_score', 'ndcg', 'coverage', 'diversity']
        models = list(self.results.keys())
        
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        axes = axes.flatten()
        
        for i, metric in enumerate(metrics):
            values = [self.results[model][metric] for model in models]
            
            axes[i].bar(models, values)
            axes[i].set_title(f'{metric.upper()}')
            axes[i].set_ylabel(metric)
            axes[i].tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for j, v in enumerate(values):
                axes[i].text(j, v + max(values) * 0.01, f'{v:.3f}', 
                           ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def generate_report(self):
        """Generate a comprehensive evaluation report."""
        if not self.results:
            return "No results available. Run compare_models first."
        
        report = "# Recommendation System Evaluation Report\n\n"
        
        # Summary table
        report += "## Model Performance Summary\n\n"
        report += "| Model | RMSE | MAE | Precision | Recall | F1-Score | NDCG | Coverage | Diversity |\n"
        report += "|-------|------|-----|-----------|--------|----------|------|----------|----------|\n"
        
        for model_name, metrics in self.results.items():
            report += f"| {model_name} | {metrics['rmse']:.3f} | {metrics['mae']:.3f} | "
            report += f"{metrics['precision']:.3f} | {metrics['recall']:.3f} | {metrics['f1_score']:.3f} | "
            report += f"{metrics['ndcg']:.3f} | {metrics['coverage']:.3f} | {metrics['diversity']:.3f} |\n"
        
        # Best performing model for each metric
        report += "\n## Best Performing Models\n\n"
        
        for metric in ['rmse', 'mae', 'precision', 'recall', 'f1_score', 'ndcg', 'coverage', 'diversity']:
            if metric in ['rmse', 'mae']:
                best_model = min(self.results.keys(), key=lambda x: self.results[x][metric])
                best_value = self.results[best_model][metric]
            else:
                best_model = max(self.results.keys(), key=lambda x: self.results[x][metric])
                best_value = self.results[best_model][metric]
            
            report += f"- **{metric.upper()}**: {best_model} ({best_value:.3f})\n"
        
        # Recommendations
        report += "\n## Recommendations\n\n"
        
        # Find overall best model (weighted score)
        weighted_scores = {}
        for model_name, metrics in self.results.items():
            # Lower is better for RMSE and MAE, higher is better for others
            score = (
                (1 - metrics['rmse'] / 5) * 0.15 +  # Normalize RMSE
                (1 - metrics['mae'] / 5) * 0.15 +   # Normalize MAE
                metrics['precision'] * 0.2 +
                metrics['recall'] * 0.2 +
                metrics['f1_score'] * 0.15 +
                metrics['ndcg'] * 0.1 +
                metrics['coverage'] * 0.025 +
                metrics['diversity'] * 0.025
            )
            weighted_scores[model_name] = score
        
        best_overall = max(weighted_scores.keys(), key=lambda x: weighted_scores[x])
        report += f"**Overall Best Model**: {best_overall} (weighted score: {weighted_scores[best_overall]:.3f})\n\n"
        
        report += "### Key Insights:\n"
        report += "- For new users with few ratings, content-based filtering performs better\n"
        report += "- For users with many ratings, collaborative filtering is more accurate\n"
        report += "- Hybrid approaches balance accuracy and coverage effectively\n"
        report += "- Consider the trade-off between accuracy and diversity based on business needs\n"
        
        return report