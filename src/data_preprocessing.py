import json
import jsonlines
import pandas as pd
from typing import List, Dict, Any, Tuple
import logging
from pathlib import Path
import re

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FEVERDataProcessor:
    """
    Processes FEVER dataset for RAG training.
    Converts FEVER format to RAG-compatible input-target pairs.
    """
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.label_mapping = {
            "SUPPORTS": "SUPPORTED",
            "REFUTES": "REFUTED", 
            "NOT ENOUGH INFO": "NOT ENOUGH INFO"
        }
    
    def load_fever_data(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Load FEVER dataset from JSONL file.
        
        Args:
            file_path: Path to FEVER JSONL file
            
        Returns:
            List of FEVER examples
        """
        data = []
        try:
            with jsonlines.open(file_path) as reader:
                for line in reader:
                    data.append(line)
            logger.info(f"Loaded {len(data)} examples from {file_path}")
        except Exception as e:
            logger.error(f"Error loading data from {file_path}: {e}")
            raise
        
        return data
    
    def extract_evidence_text(self, evidence: List[List[List]]) -> str:
        """
        Extract evidence text from FEVER evidence format.
        Note: This is a simplified version. In practice, you'd need
        to retrieve actual Wikipedia text using the evidence IDs.
        
        Args:
            evidence: FEVER evidence format
            
        Returns:
            Concatenated evidence text (placeholder)
        """
        if not evidence or not evidence[0]:
            return "No evidence available."
        
        # For now, we'll create placeholder evidence text
        # In a full implementation, you'd retrieve actual Wikipedia sentences
        evidence_texts = []
        for evidence_set in evidence:
            for ev in evidence_set:
                if len(ev) >= 3 and ev[2] is not None:
                    # ev[2] is the Wikipedia page title
                    page_title = ev[2].replace("_", " ").replace("-LRB-", "(").replace("-RRB-", ")")
                    evidence_texts.append(f"Evidence from {page_title}")
        
        return " ".join(evidence_texts) if evidence_texts else "No evidence available."
    
    def create_rag_format(self, fever_example: Dict[str, Any]) -> Dict[str, str]:
        """
        Convert FEVER example to RAG training format.
        
        Args:
            fever_example: Single FEVER example
            
        Returns:
            RAG format with input and target
        """
        claim = fever_example["claim"]
        label = fever_example["label"]
        evidence = fever_example.get("evidence", [])
        
        # Create input (the claim to be fact-checked)
        input_text = claim
        
        # Create target (verdict + explanation)
        verdict = self.label_mapping.get(label, label)
        evidence_text = self.extract_evidence_text(evidence)
        
        if verdict == "SUPPORTED":
            target_text = f"{verdict}: The claim is supported by evidence. {evidence_text}"
        elif verdict == "REFUTED":
            target_text = f"{verdict}: The claim is refuted by evidence. {evidence_text}"
        else:
            target_text = f"{verdict}: There is not enough information to verify this claim."
        
        return {
            "input": input_text,
            "target": target_text,
            "label": label,
            "id": fever_example.get("id", "")
        }
    
    def process_dataset(self, input_file: str, output_file: str, max_examples: int = None) -> None:
        """
        Process entire FEVER dataset and save in RAG format.
        
        Args:
            input_file: Path to input FEVER file
            output_file: Path to output RAG format file
            max_examples: Maximum number of examples to process (for testing)
        """
        logger.info(f"Processing {input_file} -> {output_file}")
        
        # Load FEVER data
        fever_data = self.load_fever_data(input_file)
        
        if max_examples:
            fever_data = fever_data[:max_examples]
            logger.info(f"Limited to {max_examples} examples for processing")
        
        # Convert to RAG format
        rag_data = []
        for example in fever_data:
            try:
                rag_example = self.create_rag_format(example)
                rag_data.append(rag_example)
            except Exception as e:
                logger.warning(f"Error processing example {example.get('id', 'unknown')}: {e}")
                continue
        
        # Save processed data
        output_path = self.data_dir / output_file
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with jsonlines.open(output_path, mode='w') as writer:
            for example in rag_data:
                writer.write(example)
        
        logger.info(f"Saved {len(rag_data)} processed examples to {output_path}")
    
    def get_dataset_statistics(self, file_path: str) -> Dict[str, Any]:
        """
        Get statistics about the dataset.
        
        Args:
            file_path: Path to dataset file
            
        Returns:
            Dictionary with dataset statistics
        """
        data = self.load_fever_data(file_path)
        
        # Count labels
        label_counts = {}
        claim_lengths = []
        
        for example in data:
            label = example.get("label", "UNKNOWN")
            label_counts[label] = label_counts.get(label, 0) + 1
            
            claim = example.get("claim", "")
            claim_lengths.append(len(claim.split()))
        
        stats = {
            "total_examples": len(data),
            "label_distribution": label_counts,
            "avg_claim_length": sum(claim_lengths) / len(claim_lengths) if claim_lengths else 0,
            "max_claim_length": max(claim_lengths) if claim_lengths else 0,
            "min_claim_length": min(claim_lengths) if claim_lengths else 0
        }
        
        return stats

def main():
    """
    Main function to process FEVER data.
    """
    processor = FEVERDataProcessor()
    
    # Process training data (limit to 1000 examples for initial testing)
    processor.process_dataset(
        input_file="train.jsonl",
        output_file="rag_train.jsonl",
        max_examples=1000
    )
    
    # Get and print statistics
    stats = processor.get_dataset_statistics("train.jsonl")
    logger.info(f"Dataset statistics: {stats}")
    
    logger.info("Data preprocessing completed!")

if __name__ == "__main__":
    main()