import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from rouge_score import rouge_scorer
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Tuple
import logging
import json
from pathlib import Path
import pandas as pd
from collections import defaultdict
import jsonlines
from tqdm import tqdm

from rag_model import RAGFactChecker
from training import FEVERDataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGEvaluator:
    """
    Comprehensive evaluation suite for RAG fact-checking model.
    """
    
    def __init__(self, model: RAGFactChecker, device: str = "auto"):
        self.model = model
        self.device = model.device
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        
        # Label mappings
        self.label_to_id = {
            "SUPPORTS": 0,
            "REFUTES": 1,
            "NOT ENOUGH INFO": 2
        }
        self.id_to_label = {v: k for k, v in self.label_to_id.items()}
        
        logger.info("RAG Evaluator initialized")
    
    def evaluate_dataset(self, dataset_path: str, batch_size: int = 8, max_examples: int = None) -> Dict[str, Any]:
        """
        Evaluate model on a dataset.
        
        Args:
            dataset_path: Path to evaluation dataset
            batch_size: Batch size for evaluation
            max_examples: Maximum number of examples to evaluate
            
        Returns:
            Comprehensive evaluation results
        """
        logger.info(f"Evaluating on dataset: {dataset_path}")
        
        # Load dataset
        data = self._load_evaluation_data(dataset_path, max_examples)
        
        # Get predictions
        predictions = self._get_predictions(data, batch_size)
        
        # Compute metrics
        results = self._compute_all_metrics(data, predictions)
        
        logger.info("Evaluation completed")
        return results
    
    def _load_evaluation_data(self, dataset_path: str, max_examples: int = None) -> List[Dict[str, Any]]:
        """Load evaluation data from file."""
        data = []
        with jsonlines.open(dataset_path) as reader:
            for i, line in enumerate(reader):
                if max_examples and i >= max_examples:
                    break
                data.append(line)
        
        logger.info(f"Loaded {len(data)} examples for evaluation")
        return data
    
    def _get_predictions(self, data: List[Dict[str, Any]], batch_size: int) -> List[Dict[str, Any]]:
        """Get model predictions for evaluation data."""
        self.model.eval()
        predictions = []
        
        # Process in batches
        for i in tqdm(range(0, len(data), batch_size), desc="Getting predictions"):
            batch_data = data[i:i + batch_size]
            batch_claims = [item["input"] for item in batch_data]
            
            with torch.no_grad():
                batch_results = self.model.generate_verdict(batch_claims)
            
            predictions.extend(batch_results["predictions"])
        
        return predictions
    
    def _compute_all_metrics(self, data: List[Dict[str, Any]], predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute comprehensive evaluation metrics."""
        # Extract true and predicted labels
        true_labels = []
        pred_labels = []
        true_summaries = []
        pred_summaries = []
        
        for i, (true_item, pred_item) in enumerate(zip(data, predictions)):
            # Extract labels
            true_label = true_item.get("label", "NOT ENOUGH INFO")
            pred_label = pred_item.get("verdict", "NOT ENOUGH INFO")
            
            true_labels.append(true_label)
            pred_labels.append(pred_label)
            
            # Extract summaries for ROUGE
            true_summary = true_item.get("target", "")
            pred_summary = pred_item.get("summary", "")
            
            true_summaries.append(true_summary)
            pred_summaries.append(pred_summary)
        
        # Compute classification metrics
        classification_metrics = self._compute_classification_metrics(true_labels, pred_labels)
        
        # Compute ROUGE metrics
        rouge_metrics = self._compute_rouge_metrics(true_summaries, pred_summaries)
        
        # Compute per-class metrics
        per_class_metrics = self._compute_per_class_metrics(true_labels, pred_labels)
        
        # Create confusion matrix
        confusion_matrix_data = self._create_confusion_matrix(true_labels, pred_labels)
        
        # Combine all metrics
        results = {
            "classification_metrics": classification_metrics,
            "rouge_metrics": rouge_metrics,
            "per_class_metrics": per_class_metrics,
            "confusion_matrix": confusion_matrix_data,
            "num_examples": len(data),
            "predictions": predictions[:10]  # Sample predictions
        }
        
        return results
    
    def _compute_classification_metrics(self, true_labels: List[str], pred_labels: List[str]) -> Dict[str, float]:
        """Compute classification metrics."""
        # Convert labels to numeric
        true_numeric = [self.label_to_id.get(label, 2) for label in true_labels]
        pred_numeric = [self.label_to_id.get(label, 2) for label in pred_labels]
        
        # Compute metrics
        accuracy = accuracy_score(true_numeric, pred_numeric)
        precision, recall, f1, support = precision_recall_fscore_support(
            true_numeric, pred_numeric, average='weighted', zero_division=0
        )
        
        # Macro averages
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            true_numeric, pred_numeric, average='macro', zero_division=0
        )
        
        return {
            "accuracy": accuracy,
            "precision_weighted": precision,
            "recall_weighted": recall,
            "f1_weighted": f1,
            "precision_macro": precision_macro,
            "recall_macro": recall_macro,
            "f1_macro": f1_macro
        }
    
    def _compute_rouge_metrics(self, true_summaries: List[str], pred_summaries: List[str]) -> Dict[str, float]:
        """Compute ROUGE metrics for summary quality."""
        rouge_scores = defaultdict(list)
        
        for true_summary, pred_summary in zip(true_summaries, pred_summaries):
            if true_summary and pred_summary:
                scores = self.rouge_scorer.score(true_summary, pred_summary)
                
                for metric, score in scores.items():
                    rouge_scores[f"{metric}_precision"].append(score.precision)
                    rouge_scores[f"{metric}_recall"].append(score.recall)
                    rouge_scores[f"{metric}_fmeasure"].append(score.fmeasure)
        
        # Average scores
        avg_rouge_scores = {}
        for metric, scores in rouge_scores.items():
            avg_rouge_scores[metric] = np.mean(scores) if scores else 0.0
        
        return avg_rouge_scores
    
    def _compute_per_class_metrics(self, true_labels: List[str], pred_labels: List[str]) -> Dict[str, Dict[str, float]]:
        """Compute per-class precision, recall, and F1."""
        true_numeric = [self.label_to_id.get(label, 2) for label in true_labels]
        pred_numeric = [self.label_to_id.get(label, 2) for label in pred_labels]
        
        precision, recall, f1, support = precision_recall_fscore_support(
            true_numeric, pred_numeric, average=None, zero_division=0
        )
        
        per_class_metrics = {}
        for i, label in enumerate(["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]):
            if i < len(precision):
                per_class_metrics[label] = {
                    "precision": precision[i],
                    "recall": recall[i],
                    "f1": f1[i],
                    "support": int(support[i]) if i < len(support) else 0
                }
        
        return per_class_metrics
    
    def _create_confusion_matrix(self, true_labels: List[str], pred_labels: List[str]) -> Dict[str, Any]:
        """Create confusion matrix data."""
        true_numeric = [self.label_to_id.get(label, 2) for label in true_labels]
        pred_numeric = [self.label_to_id.get(label, 2) for label in pred_labels]
        
        cm = confusion_matrix(true_numeric, pred_numeric)
        
        return {
            "matrix": cm.tolist(),
            "labels": ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]
        }
    
    def plot_confusion_matrix(self, confusion_matrix_data: Dict[str, Any], save_path: str = None):
        """Plot and save confusion matrix."""
        cm = np.array(confusion_matrix_data["matrix"])
        labels = confusion_matrix_data["labels"]
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=labels,
            yticklabels=labels
        )
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")
        
        plt.show()
    
    def plot_metrics_comparison(self, results: Dict[str, Any], save_path: str = None):
        """Plot metrics comparison."""
        per_class = results["per_class_metrics"]
        
        # Prepare data for plotting
        labels = list(per_class.keys())
        precision = [per_class[label]["precision"] for label in labels]
        recall = [per_class[label]["recall"] for label in labels]
        f1 = [per_class[label]["f1"] for label in labels]
        
        x = np.arange(len(labels))
        width = 0.25
        
        plt.figure(figsize=(10, 6))
        plt.bar(x - width, precision, width, label='Precision', alpha=0.8)
        plt.bar(x, recall, width, label='Recall', alpha=0.8)
        plt.bar(x + width, f1, width, label='F1-Score', alpha=0.8)
        
        plt.xlabel('Classes')
        plt.ylabel('Score')
        plt.title('Per-Class Performance Metrics')
        plt.xticks(x, labels, rotation=45)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Metrics comparison saved to {save_path}")
        
        plt.show()
    
    def save_results(self, results: Dict[str, Any], save_path: str):
        """Save evaluation results to file."""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = self._make_serializable(results)
        
        with open(save_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        logger.info(f"Results saved to {save_path}")
    
    def _make_serializable(self, obj):
        """Make object JSON serializable."""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        else:
            return obj
    
    def print_summary(self, results: Dict[str, Any]):
        """Print evaluation summary."""
        print("\n" + "="*50)
        print("RAG FACT-CHECKING EVALUATION SUMMARY")
        print("="*50)
        
        # Classification metrics
        cls_metrics = results["classification_metrics"]
        print(f"\nClassification Metrics:")
        print(f"  Accuracy: {cls_metrics['accuracy']:.4f}")
        print(f"  F1 (Weighted): {cls_metrics['f1_weighted']:.4f}")
        print(f"  F1 (Macro): {cls_metrics['f1_macro']:.4f}")
        print(f"  Precision (Weighted): {cls_metrics['precision_weighted']:.4f}")
        print(f"  Recall (Weighted): {cls_metrics['recall_weighted']:.4f}")
        
        # ROUGE metrics
        rouge_metrics = results["rouge_metrics"]
        print(f"\nROUGE Metrics:")
        for metric, score in rouge_metrics.items():
            if "fmeasure" in metric:
                print(f"  {metric}: {score:.4f}")
        
        # Per-class metrics
        per_class = results["per_class_metrics"]
        print(f"\nPer-Class Metrics:")
        for label, metrics in per_class.items():
            print(f"  {label}:")
            print(f"    Precision: {metrics['precision']:.4f}")
            print(f"    Recall: {metrics['recall']:.4f}")
            print(f"    F1: {metrics['f1']:.4f}")
            print(f"    Support: {metrics['support']}")
        
        print(f"\nTotal Examples Evaluated: {results['num_examples']}")
        print("="*50)

def evaluate_model(model_path: str, dataset_path: str, output_dir: str = "results"):
    """Convenience function to evaluate a trained model."""
    from rag_model import create_model
    
    # Load model
    model = create_model()
    model.load_model(model_path)
    
    # Create evaluator
    evaluator = RAGEvaluator(model)
    
    # Run evaluation
    results = evaluator.evaluate_dataset(dataset_path, max_examples=100)  # Limit for testing
    
    # Save results
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    evaluator.save_results(results, output_dir / "evaluation_results.json")
    evaluator.plot_confusion_matrix(results["confusion_matrix"], output_dir / "confusion_matrix.png")
    evaluator.plot_metrics_comparison(results, output_dir / "metrics_comparison.png")
    
    # Print summary
    evaluator.print_summary(results)
    
    return results

if __name__ == "__main__":
    # Example usage
    logger.info("Running evaluation example...")
    
    # This would be used after training
    # results = evaluate_model(
    #     model_path="models/checkpoints/final_model",
    #     dataset_path="data/rag_train.jsonl",
    #     output_dir="results"
    # )
    
    logger.info("Evaluation module ready for use!")