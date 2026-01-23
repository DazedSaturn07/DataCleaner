"""
Model Trainer for the Hybrid Intelligent Dataset Cleaner.
Handles training of ML and DL models on clean reference data.
"""

import os
import random
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime

import numpy as np
import pandas as pd
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from .utils import (
    get_logger, load_dataset, save_dataset, console,
    DATA_DIR, MODELS_DIR
)
from .profiler import DataProfiler
from .classical_ml import ClassicalMLCleaner
from .deep_learning import DeepAnomalyDetector, PatternLearner


# ============================================================================
# SYNTHETIC DATA GENERATOR
# ============================================================================
class SyntheticDirtyGenerator:
    """
    Generates synthetic dirty data from clean datasets for training.
    """
    
    def __init__(self, seed: int = 42):
        """
        Initialize the generator.
        
        Args:
            seed: Random seed for reproducibility
        """
        self.logger = get_logger()
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)
    
    def generate_dirty_version(
        self,
        df: pd.DataFrame,
        missing_rate: float = 0.15,
        duplicate_rate: float = 0.05,
        format_corruption_rate: float = 0.1,
        outlier_rate: float = 0.03
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Generate a dirty version of a clean dataset.
        
        Args:
            df: Clean DataFrame
            missing_rate: Rate of missing value injection
            duplicate_rate: Rate of duplicate injection
            format_corruption_rate: Rate of format corruption
            outlier_rate: Rate of outlier injection
            
        Returns:
            Tuple of (dirty DataFrame, corruption log)
        """
        self.logger.info("[bold cyan]Synthetic Generator:[/] Creating dirty data")
        
        dirty = df.copy()
        corruption_log = {
            'missing_injected': 0,
            'duplicates_injected': 0,
            'formats_corrupted': 0,
            'outliers_injected': 0
        }
        
        # Inject missing values
        dirty, missing_count = self._inject_missing(dirty, missing_rate)
        corruption_log['missing_injected'] = missing_count
        
        # Inject duplicates
        dirty, dup_count = self._inject_duplicates(dirty, duplicate_rate)
        corruption_log['duplicates_injected'] = dup_count
        
        # Corrupt formats
        dirty, format_count = self._corrupt_formats(dirty, format_corruption_rate)
        corruption_log['formats_corrupted'] = format_count
        
        # Inject outliers
        dirty, outlier_count = self._inject_outliers(dirty, outlier_rate)
        corruption_log['outliers_injected'] = outlier_count
        
        self.logger.info(f"  Corruptions applied: {corruption_log}")
        
        return dirty, corruption_log
    
    def _inject_missing(
        self, 
        df: pd.DataFrame, 
        rate: float
    ) -> Tuple[pd.DataFrame, int]:
        """Inject missing values randomly."""
        total_cells = df.shape[0] * df.shape[1]
        n_missing = int(total_cells * rate)
        
        count = 0
        for _ in range(n_missing):
            row = random.randint(0, df.shape[0] - 1)
            col = random.randint(0, df.shape[1] - 1)
            df.iat[row, col] = np.nan
            count += 1
        
        return df, count
    
    def _inject_duplicates(
        self, 
        df: pd.DataFrame, 
        rate: float
    ) -> Tuple[pd.DataFrame, int]:
        """Inject duplicate rows."""
        n_duplicates = int(len(df) * rate)
        
        if n_duplicates > 0 and len(df) > 0:
            sample_indices = np.random.choice(df.index, size=n_duplicates, replace=True)
            duplicates = df.loc[sample_indices].copy()
            df = pd.concat([df, duplicates], ignore_index=True)
        
        return df, n_duplicates
    
    def _corrupt_formats(
        self, 
        df: pd.DataFrame, 
        rate: float
    ) -> Tuple[pd.DataFrame, int]:
        """Corrupt data formats (add whitespace, change case, etc.)."""
        count = 0
        object_cols = df.select_dtypes(include=['object']).columns
        
        for col in object_cols:
            n_corrupt = int(len(df) * rate)
            indices = np.random.choice(df.index, size=min(n_corrupt, len(df)), replace=False)
            
            for idx in indices:
                if pd.notna(df.at[idx, col]):
                    value = str(df.at[idx, col])
                    corruption = random.choice([
                        lambda x: f"  {x}",  # Add leading space
                        lambda x: f"{x}  ",  # Add trailing space
                        lambda x: x.upper(),  # Change case
                        lambda x: x.lower(),
                    ])
                    df.at[idx, col] = corruption(value)
                    count += 1
        
        return df, count
    
    def _inject_outliers(
        self, 
        df: pd.DataFrame, 
        rate: float
    ) -> Tuple[pd.DataFrame, int]:
        """Inject outlier values in numeric columns."""
        count = 0
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            non_null = df[col].dropna()
            if len(non_null) == 0:
                continue
            
            n_outliers = int(len(df) * rate)
            indices = np.random.choice(df.index, size=min(n_outliers, len(df)), replace=False)
            
            mean = non_null.mean()
            std = non_null.std()
            
            for idx in indices:
                # Generate outlier (3-5 std from mean)
                multiplier = random.uniform(3, 5)
                sign = random.choice([-1, 1])
                outlier_value = mean + sign * multiplier * std
                df.at[idx, col] = outlier_value
                count += 1
        
        return df, count


# ============================================================================
# MODEL TRAINER
# ============================================================================
class ModelTrainer:
    """
    Orchestrates training of all models (Classical ML + Deep Learning).
    """
    
    def __init__(
        self,
        training_data_dir: Optional[Path] = None,
        models_dir: Optional[Path] = None
    ):
        """
        Initialize the trainer.
        
        Args:
            training_data_dir: Directory containing clean training data
            models_dir: Directory for saving trained models
        """
        self.logger = get_logger()
        self.training_data_dir = training_data_dir or DATA_DIR / "training"
        self.models_dir = models_dir or MODELS_DIR
        
        self.training_data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        # Components
        self.profiler = DataProfiler()
        self.dirty_generator = SyntheticDirtyGenerator()
        self.ml_cleaner = ClassicalMLCleaner(model_dir=self.models_dir / "classical")
        self.dl_detector = DeepAnomalyDetector(model_dir=self.models_dir / "deep_learning")
        self.pattern_learner = PatternLearner()
    
    def train_all(self, generate_synthetic: bool = True, max_rows_per_file: int = 100000) -> Dict[str, Any]:
        """
        Train all models on available training data.
        
        Args:
            generate_synthetic: Whether to generate synthetic dirty data
            max_rows_per_file: Maximum rows to sample from each file (for memory efficiency)
            
        Returns:
            Training results dictionary
        """
        self.logger.info("=" * 60)
        self.logger.info("[bold magenta]MODEL TRAINING[/]")
        self.logger.info("=" * 60)
        
        results = {
            'datasets_processed': 0,
            'total_rows_trained': 0,
            'classical_ml_trained': False,
            'deep_learning_trained': False,
            'patterns_learned': False,
            'errors': []
        }
        
        # Find training datasets
        training_files = self._find_training_files()
        
        if not training_files:
            self.logger.warning("No training data found. Creating sample dataset...")
            self._create_sample_training_data()
            training_files = self._find_training_files()
        
        if not training_files:
            self.logger.error("Failed to create or find training data")
            results['errors'].append("No training data available")
            return results
        
        self.logger.info(f"Found {len(training_files)} training files")
        self.logger.info(f"[dim]Max rows per file: {max_rows_per_file:,} (for memory efficiency)[/]")
        
        # Combine all training data
        all_clean_data = []
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console
        ) as progress:
            
            task = progress.add_task("Processing training files...", total=len(training_files))
            
            for file_path in training_files:
                try:
                    self.logger.info(f"\nProcessing: {file_path.name}")
                    
                    # Load clean data with sampling
                    clean_df = load_dataset(file_path, max_rows=max_rows_per_file)
                    original_rows = len(clean_df)
                    
                    all_clean_data.append(clean_df)
                    results['total_rows_trained'] += len(clean_df)
                    
                    # Generate synthetic dirty version (optional, for validation)
                    if generate_synthetic and len(clean_df) <= 50000:  # Only for smaller datasets
                        dirty_df, _ = self.dirty_generator.generate_dirty_version(clean_df.copy())
                        dirty_path = DATA_DIR / "synthetic_dirty" / f"{file_path.stem}_dirty.csv"
                        dirty_df.to_csv(dirty_path, index=False)
                    
                    results['datasets_processed'] += 1
                    
                except Exception as e:
                    self.logger.error(f"Error processing {file_path}: {e}")
                    results['errors'].append(f"{file_path.name}: {str(e)[:100]}")
                
                progress.advance(task)
        
        # Combine datasets
        if all_clean_data:
            combined_clean = pd.concat(all_clean_data, ignore_index=True)
            self.logger.info(f"\nCombined training data: {len(combined_clean):,} rows")
            
            # Train Classical ML
            self.logger.info("\n[bold cyan]Training Classical ML Models...[/]")
            try:
                self.ml_cleaner.process(combined_clean, impute_missing=False, detect_outliers=False)
                self.ml_cleaner.save_models()
                results['classical_ml_trained'] = True
                self.logger.info("  Classical ML models saved")
            except Exception as e:
                self.logger.error(f"Classical ML training failed: {e}")
                results['errors'].append(f"Classical ML: {e}")
            
            # Train Deep Learning
            self.logger.info("\n[bold cyan]Training Deep Learning Models...[/]")
            try:
                self.dl_detector.fit(combined_clean)
                self.dl_detector.save_model()
                results['deep_learning_trained'] = True
                self.logger.info("  Deep learning model saved")
            except Exception as e:
                self.logger.error(f"Deep learning training failed: {e}")
                results['errors'].append(f"Deep Learning: {e}")
            
            # Learn patterns
            self.logger.info("\n[bold cyan]Learning Data Patterns...[/]")
            try:
                self.pattern_learner.learn_patterns(combined_clean)
                results['patterns_learned'] = True
                self.logger.info("  Pattern learning complete")
            except Exception as e:
                self.logger.error(f"Pattern learning failed: {e}")
                results['errors'].append(f"Pattern Learning: {e}")
        
        self._log_training_results(results)
        return results
    
    def _find_training_files(self) -> List[Path]:
        """Find all training data files."""
        files = []
        
        # All supported formats including new ones
        extensions = [
            '*.csv', '*.xlsx', '*.xls',        # Standard
            '*.parquet', '*.pq',                # Parquet
            '*.h5', '*.hdf5', '*.hdf',          # HDF5
            '*.feather', '*.ftr',               # Feather
            '*.json',                           # JSON
        ]
        
        for ext in extensions:
            files.extend(self.training_data_dir.glob(ext))
        
        return files
    
    def _create_sample_training_data(self):
        """Create sample training data if none exists."""
        self.logger.info("Creating sample training dataset...")
        
        # Create a diverse sample dataset
        np.random.seed(42)
        n_samples = 1000
        
        sample_data = pd.DataFrame({
            'id': range(1, n_samples + 1),
            'name': [f"Item_{i}" for i in range(1, n_samples + 1)],
            'category': np.random.choice(['Electronics', 'Clothing', 'Food', 'Books', 'Home'], n_samples),
            'price': np.round(np.random.uniform(10, 500, n_samples), 2),
            'quantity': np.random.randint(1, 100, n_samples),
            'rating': np.round(np.random.uniform(1, 5, n_samples), 1),
            'in_stock': np.random.choice([True, False], n_samples),
            'date_added': pd.date_range('2023-01-01', periods=n_samples, freq='H').strftime('%Y-%m-%d'),
            'description': [f"Product description for item {i}" for i in range(1, n_samples + 1)],
            'weight_kg': np.round(np.random.uniform(0.1, 50, n_samples), 2)
        })
        
        sample_path = self.training_data_dir / "sample_products.csv"
        sample_data.to_csv(sample_path, index=False)
        self.logger.info(f"Created sample data: {sample_path}")
        
        # Create another sample - customer data
        customer_data = pd.DataFrame({
            'customer_id': range(1, 501),
            'first_name': [f"First{i}" for i in range(1, 501)],
            'last_name': [f"Last{i}" for i in range(1, 501)],
            'email': [f"user{i}@example.com" for i in range(1, 501)],
            'age': np.random.randint(18, 80, 500),
            'city': np.random.choice(['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix'], 500),
            'account_balance': np.round(np.random.uniform(0, 10000, 500), 2),
            'is_premium': np.random.choice([True, False], 500),
            'signup_date': pd.date_range('2020-01-01', periods=500, freq='D').strftime('%Y-%m-%d')
        })
        
        customer_path = self.training_data_dir / "sample_customers.csv"
        customer_data.to_csv(customer_path, index=False)
        self.logger.info(f"Created sample data: {customer_path}")
    
    def _log_training_results(self, results: Dict[str, Any]):
        """Log training results summary."""
        self.logger.info("")
        self.logger.info("=" * 60)
        self.logger.info("[bold green]TRAINING COMPLETE[/]")
        self.logger.info("=" * 60)
        self.logger.info(f"  Datasets processed: {results['datasets_processed']}")
        self.logger.info(f"  Total rows trained: {results.get('total_rows_trained', 0):,}")
        self.logger.info(f"  Classical ML: {'✓' if results['classical_ml_trained'] else '✗'}")
        self.logger.info(f"  Deep Learning: {'✓' if results['deep_learning_trained'] else '✗'}")
        self.logger.info(f"  Pattern Learning: {'✓' if results['patterns_learned'] else '✗'}")
        
        if results['errors']:
            self.logger.warning(f"  Errors: {len(results['errors'])}")


def train_models(
    training_data_dir: Optional[Path] = None,
    generate_synthetic: bool = True
) -> Dict[str, Any]:
    """
    Convenience function to train all models.
    
    Args:
        training_data_dir: Directory with training data
        generate_synthetic: Whether to generate synthetic dirty data
        
    Returns:
        Training results
    """
    trainer = ModelTrainer(training_data_dir=training_data_dir)
    return trainer.train_all(generate_synthetic=generate_synthetic)
