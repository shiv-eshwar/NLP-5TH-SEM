import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
import jsonlines
import numpy as np
from typing import Dict, List, Any, Tuple
import logging
from pathlib import Path
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime
import os

from rag_model import RAGFactChecker, create_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FEVERDataset(Dataset):
    """
    Dataset class for FEVER data in RAG format.
    """
    
    def __init__(self, data_path: str, tokenizer, max_length: int = 512):
        self.data = self._load_data(data_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def _load_data(self, data_path: str) -> List[Dict[str, Any]]:
        """Load data from JSONL file."""
        data = []
        with jsonlines.open(data_path) as reader:
            for line in reader:
                data.append(line)
        logger.info(f"Loaded {len(data)} examples from {data_path}")
        return data
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        example = self.data[idx]
        
        # Tokenize input (claim)
        input_encoding = self.tokenizer(
            example["input"],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        # Tokenize target (verdict + explanation)
        target_encoding = self.tokenizer(
            example["target"],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        return {
            "input_ids": input_encoding["input_ids"].squeeze(),
            "attention_mask": input_encoding["attention_mask"].squeeze(),
            "labels": target_encoding["input_ids"].squeeze(),
            "label_attention_mask": target_encoding["attention_mask"].squeeze(),
            "original_label": example.get("label", "UNKNOWN")
        }

class RAGTrainer:
    """
    Trainer class for RAG fact-checking model.
    """
    
    def __init__(
        self,
        model: RAGFactChecker,
        train_dataset: Dataset,
        val_dataset: Dataset = None,
        batch_size: int = 4,
        learning_rate: float = 5e-5,
        num_epochs: int = 3,
        warmup_steps: int = 100,
        save_dir: str = "models/checkpoints",
        log_steps: int = 100,
        eval_steps: int = 500,
        save_steps: int = 1000
    ):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.warmup_steps = warmup_steps
        self.save_dir = Path(save_dir)
        self.log_steps = log_steps
        self.eval_steps = eval_steps
        self.save_steps = save_steps
        
        # Create save directory
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup data loaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0  # Set to 0 for Windows compatibility
        )
        
        if val_dataset:
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=0
            )
        
        # Setup optimizer and scheduler
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=0.01
        )
        
        total_steps = len(self.train_loader) * num_epochs
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        # Training metrics
        self.train_losses = []
        self.val_losses = []
        self.learning_rates = []
        
        logger.info(f"Trainer initialized with {len(self.train_loader)} training batches")
    
    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.num_epochs}")
        
        for step, batch in enumerate(progress_bar):
            # Move batch to device
            batch = {k: v.to(self.model.device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            
            # Forward pass
            outputs = self.model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"]
            )
            
            loss = outputs.loss
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Update weights
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad()
            
            # Update metrics
            total_loss += loss.item()
            num_batches += 1
            
            # Logging
            if step % self.log_steps == 0:
                current_lr = self.scheduler.get_last_lr()[0]
                self.learning_rates.append(current_lr)
                
                logger.info(
                    f"Epoch {epoch+1}, Step {step}, "
                    f"Loss: {loss.item():.4f}, "
                    f"LR: {current_lr:.2e}"
                )
            
            # Validation
            if self.val_dataset and step % self.eval_steps == 0 and step > 0:
                val_loss = self.evaluate()
                self.val_losses.append(val_loss)
                logger.info(f"Validation Loss: {val_loss:.4f}")
                self.model.train()  # Back to training mode
            
            # Save checkpoint
            if step % self.save_steps == 0 and step > 0:
                self.save_checkpoint(epoch, step)
            
            # Update progress bar
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        avg_loss = total_loss / num_batches
        self.train_losses.append(avg_loss)
        
        return avg_loss
    
    def evaluate(self) -> float:
        """Evaluate on validation set."""
        if not self.val_dataset:
            return 0.0
        
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                batch = {k: v.to(self.model.device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
                
                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"]
                )
                
                total_loss += outputs.loss.item()
                num_batches += 1
        
        return total_loss / num_batches if num_batches > 0 else 0.0
    
    def train(self) -> Dict[str, List[float]]:
        """Full training loop."""
        logger.info("Starting training...")
        
        for epoch in range(self.num_epochs):
            logger.info(f"\n=== Epoch {epoch+1}/{self.num_epochs} ===")
            
            # Train epoch
            train_loss = self.train_epoch(epoch)
            
            # Evaluate
            if self.val_dataset:
                val_loss = self.evaluate()
                logger.info(f"Epoch {epoch+1} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            else:
                logger.info(f"Epoch {epoch+1} - Train Loss: {train_loss:.4f}")
            
            # Save epoch checkpoint
            self.save_checkpoint(epoch, "epoch_end")
        
        # Save final model
        self.save_final_model()
        
        # Plot training curves
        self.plot_training_curves()
        
        logger.info("Training completed!")
        
        return {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "learning_rates": self.learning_rates
        }
    
    def save_checkpoint(self, epoch: int, step: Any):
        """Save training checkpoint."""
        checkpoint_dir = self.save_dir / f"checkpoint-epoch-{epoch+1}-step-{step}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        self.model.save_model(checkpoint_dir)
        
        # Save training state
        training_state = {
            "epoch": epoch,
            "step": step,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "learning_rates": self.learning_rates,
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict()
        }
        
        with open(checkpoint_dir / "training_state.json", "w") as f:
            json.dump(training_state, f, indent=2)
        
        logger.info(f"Checkpoint saved to {checkpoint_dir}")
    
    def save_final_model(self):
        """Save final trained model."""
        final_dir = self.save_dir / "final_model"
        self.model.save_model(final_dir)
        logger.info(f"Final model saved to {final_dir}")
    
    def plot_training_curves(self):
        """Plot and save training curves."""
        plt.figure(figsize=(12, 4))
        
        # Loss curves
        plt.subplot(1, 2, 1)
        plt.plot(self.train_losses, label="Train Loss")
        if self.val_losses:
            plt.plot(self.val_losses, label="Val Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training and Validation Loss")
        plt.legend()
        plt.grid(True)
        
        # Learning rate curve
        plt.subplot(1, 2, 2)
        plt.plot(self.learning_rates)
        plt.xlabel("Steps")
        plt.ylabel("Learning Rate")
        plt.title("Learning Rate Schedule")
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig(self.save_dir / "training_curves.png", dpi=300, bbox_inches="tight")
        plt.close()
        
        logger.info(f"Training curves saved to {self.save_dir / 'training_curves.png'}")

def create_datasets(train_file: str, val_file: str = None, tokenizer = None, max_length: int = 512):
    """Create training and validation datasets."""
    train_dataset = FEVERDataset(train_file, tokenizer, max_length)
    
    val_dataset = None
    if val_file and Path(val_file).exists():
        val_dataset = FEVERDataset(val_file, tokenizer, max_length)
    
    return train_dataset, val_dataset

def main():
    """Main training function."""
    # Configuration
    config = {
        "model_name": "facebook/rag-sequence-nq",
        "use_pretrained_rag": True,
        "device": "auto"
    }
    
    training_config = {
        "batch_size": 2,  # Small batch size for initial testing
        "learning_rate": 5e-5,
        "num_epochs": 2,
        "warmup_steps": 50,
        "save_dir": "models/checkpoints",
        "log_steps": 10,
        "eval_steps": 50,
        "save_steps": 100
    }
    
    # Create model
    logger.info("Creating RAG model...")
    model = create_model(config)
    
    # Create datasets
    logger.info("Loading datasets...")
    train_dataset, val_dataset = create_datasets(
        train_file="data/rag_train.jsonl",
        val_file=None,  # No validation file for now
        tokenizer=model.tokenizer,
        max_length=512
    )
    
    # Create trainer
    logger.info("Creating trainer...")
    trainer = RAGTrainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        **training_config
    )
    
    # Start training
    logger.info("Starting training process...")
    training_history = trainer.train()
    
    logger.info("Training completed successfully!")
    return training_history

if __name__ == "__main__":
    main()