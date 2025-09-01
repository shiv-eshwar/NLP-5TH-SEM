import torch
import torch.nn as nn
from transformers import (
    RagTokenizer, RagRetriever, RagSequenceForGeneration,
    DPRQuestionEncoder, DPRQuestionEncoderTokenizer,
    BartForConditionalGeneration, BartTokenizer,
    AutoTokenizer, AutoModel
)
from typing import Dict, List, Optional, Tuple, Any
import logging
import numpy as np
from pathlib import Path
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGFactChecker(nn.Module):
    """
    RAG-based fact-checking model that combines retrieval and generation
    for fact-checked news summarization.
    """
    
    def __init__(
        self,
        model_name: str = "facebook/rag-sequence-nq",
        retriever_name: str = "facebook/dpr-question_encoder-single-nq-base",
        generator_name: str = "facebook/bart-large",
        index_name: str = "exact",
        use_pretrained_rag: bool = True,
        device: str = "auto"
    ):
        super().__init__()
        
        self.device = self._setup_device(device)
        self.use_pretrained_rag = use_pretrained_rag
        
        if use_pretrained_rag:
            self._init_pretrained_rag(model_name, index_name)
        else:
            self._init_custom_rag(retriever_name, generator_name)
        
        self.to(self.device)
        logger.info(f"RAG model initialized on {self.device}")
    
    def _setup_device(self, device: str) -> torch.device:
        """Setup computation device."""
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        
        return torch.device(device)
    
    def _init_pretrained_rag(self, model_name: str, index_name: str):
        """Initialize pre-trained RAG model."""
        logger.info(f"Loading pre-trained RAG model: {model_name}")
        
        # Load tokenizer
        self.tokenizer = RagTokenizer.from_pretrained(model_name)
        
        # Load retriever
        self.retriever = RagRetriever.from_pretrained(
            model_name,
            index_name=index_name,
            use_dummy_dataset=True  # Use dummy dataset for initial setup
        )
        
        # Load RAG model
        self.model = RagSequenceForGeneration.from_pretrained(
            model_name,
            retriever=self.retriever
        )
        
        # Add special tokens for fact-checking
        special_tokens = ["<SUPPORTED>", "<REFUTED>", "<NOT_ENOUGH_INFO>"]
        self.tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
        self.model.resize_token_embeddings(len(self.tokenizer))
    
    def _init_custom_rag(self, retriever_name: str, generator_name: str):
        """Initialize custom RAG components."""
        logger.info(f"Building custom RAG with retriever: {retriever_name}, generator: {generator_name}")
        
        # Load question encoder for retrieval
        self.question_encoder_tokenizer = DPRQuestionEncoderTokenizer.from_pretrained(retriever_name)
        self.question_encoder = DPRQuestionEncoder.from_pretrained(retriever_name)
        
        # Load generator
        self.generator_tokenizer = BartTokenizer.from_pretrained(generator_name)
        self.generator = BartForConditionalGeneration.from_pretrained(generator_name)
        
        # For simplicity, we'll use the generator tokenizer as main tokenizer
        self.tokenizer = self.generator_tokenizer
        
        # Add special tokens
        special_tokens = ["<SUPPORTED>", "<REFUTED>", "<NOT_ENOUGH_INFO>"]
        self.tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
        self.generator.resize_token_embeddings(len(self.tokenizer))
    
    def encode_question(self, questions: List[str]) -> torch.Tensor:
        """Encode questions for retrieval."""
        if self.use_pretrained_rag:
            # Use RAG's built-in question encoding
            inputs = self.tokenizer(questions, return_tensors="pt", padding=True, truncation=True)
            return inputs.to(self.device)
        else:
            # Use custom question encoder
            inputs = self.question_encoder_tokenizer(
                questions, return_tensors="pt", padding=True, truncation=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                question_embeddings = self.question_encoder(**inputs).pooler_output
            return question_embeddings
    
    def retrieve_evidence(self, questions: List[str], top_k: int = 5) -> List[List[str]]:
        """Retrieve evidence for given questions."""
        if self.use_pretrained_rag:
            # Use RAG's built-in retrieval
            inputs = self.tokenizer(questions, return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Get retrieved documents
            retrieved_docs = self.retriever.retrieve(inputs["input_ids"], top_k=top_k)
            
            # Extract text from retrieved documents
            evidence_list = []
            for i in range(len(questions)):
                docs = retrieved_docs.retrieved_doc_embeds[i]
                # This is a simplified extraction - in practice you'd get actual text
                evidence = [f"Retrieved evidence {j+1}" for j in range(top_k)]
                evidence_list.append(evidence)
            
            return evidence_list
        else:
            # Placeholder for custom retrieval
            # In practice, you'd implement FAISS-based retrieval here
            return [[f"Custom evidence {j+1} for question {i+1}" for j in range(top_k)] for i in range(len(questions))]
    
    def generate_verdict(self, claims: List[str], evidence_list: List[List[str]] = None) -> Dict[str, Any]:
        """Generate fact-checking verdict with evidence."""
        if self.use_pretrained_rag:
            return self._generate_with_rag(claims, evidence_list)
        else:
            return self._generate_with_custom(claims, evidence_list)
    
    def _generate_with_rag(self, claims: List[str], evidence_list: List[List[str]] = None) -> Dict[str, Any]:
        """Generate using pre-trained RAG model."""
        inputs = self.tokenizer(claims, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=150,
                num_beams=4,
                early_stopping=True,
                do_sample=False
            )
        
        # Decode outputs
        generated_texts = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        
        # Parse verdicts and confidence (simplified)
        results = []
        for i, text in enumerate(generated_texts):
            verdict = self._extract_verdict(text)
            results.append({
                "claim": claims[i],
                "verdict": verdict,
                "summary": text,
                "evidence": evidence_list[i] if evidence_list else [],
                "confidence": 0.8  # Placeholder confidence
            })
        
        return {"predictions": results}
    
    def _generate_with_custom(self, claims: List[str], evidence_list: List[List[str]] = None) -> Dict[str, Any]:
        """Generate using custom generator."""
        # Prepare input with evidence
        inputs_with_evidence = []
        for i, claim in enumerate(claims):
            evidence = evidence_list[i] if evidence_list else []
            evidence_text = " ".join(evidence[:3])  # Use top 3 evidence
            input_text = f"Claim: {claim} Evidence: {evidence_text}"
            inputs_with_evidence.append(input_text)
        
        # Tokenize
        inputs = self.tokenizer(
            inputs_with_evidence, 
            return_tensors="pt", 
            padding=True, 
            truncation=True,
            max_length=512
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate
        with torch.no_grad():
            outputs = self.generator.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=150,
                num_beams=4,
                early_stopping=True,
                do_sample=False
            )
        
        # Decode
        generated_texts = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        
        # Parse results
        results = []
        for i, text in enumerate(generated_texts):
            verdict = self._extract_verdict(text)
            results.append({
                "claim": claims[i],
                "verdict": verdict,
                "summary": text,
                "evidence": evidence_list[i] if evidence_list else [],
                "confidence": 0.8
            })
        
        return {"predictions": results}
    
    def _extract_verdict(self, text: str) -> str:
        """Extract verdict from generated text."""
        text_upper = text.upper()
        if "SUPPORTED" in text_upper or "SUPPORTS" in text_upper:
            return "SUPPORTS"
        elif "REFUTED" in text_upper or "REFUTES" in text_upper:
            return "REFUTES"
        elif "NOT ENOUGH" in text_upper:
            return "NOT ENOUGH INFO"
        else:
            return "NOT ENOUGH INFO"  # Default
    
    def forward(self, input_ids, attention_mask=None, labels=None):
        """Forward pass for training."""
        if self.use_pretrained_rag:
            return self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
        else:
            # Custom forward pass
            return self.generator(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
    
    def save_model(self, save_path: str):
        """Save model and tokenizer."""
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        if self.use_pretrained_rag:
            self.model.save_pretrained(save_path)
            self.tokenizer.save_pretrained(save_path)
        else:
            self.generator.save_pretrained(save_path / "generator")
            self.question_encoder.save_pretrained(save_path / "question_encoder")
            self.tokenizer.save_pretrained(save_path / "tokenizer")
        
        logger.info(f"Model saved to {save_path}")
    
    def load_model(self, load_path: str):
        """Load model and tokenizer."""
        load_path = Path(load_path)
        
        if self.use_pretrained_rag:
            self.model = RagSequenceForGeneration.from_pretrained(load_path)
            self.tokenizer = RagTokenizer.from_pretrained(load_path)
        else:
            self.generator = BartForConditionalGeneration.from_pretrained(load_path / "generator")
            self.question_encoder = DPRQuestionEncoder.from_pretrained(load_path / "question_encoder")
            self.tokenizer = BartTokenizer.from_pretrained(load_path / "tokenizer")
        
        self.to(self.device)
        logger.info(f"Model loaded from {load_path}")

def create_model(config: Dict[str, Any] = None) -> RAGFactChecker:
    """Factory function to create RAG model."""
    if config is None:
        config = {
            "model_name": "facebook/rag-sequence-nq",
            "use_pretrained_rag": True,
            "device": "auto"
        }
    
    return RAGFactChecker(**config)

if __name__ == "__main__":
    # Test model creation
    model = create_model()
    
    # Test inference
    test_claims = ["The Boston Celtics play at TD Garden."]
    results = model.generate_verdict(test_claims)
    
    print("Test Results:")
    for result in results["predictions"]:
        print(f"Claim: {result['claim']}")
        print(f"Verdict: {result['verdict']}")
        print(f"Summary: {result['summary']}")
        print("-" * 50)