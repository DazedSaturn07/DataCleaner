#!/usr/bin/env python3
"""
Hybrid Intelligent Dataset Cleaner - Model Training

Usage:
    python train_models.py

This script will:
1. Load clean training data from data/training/
2. Generate synthetic dirty versions for training
3. Train classical ML models (column importance, imputation strategies)
4. Train deep learning models (autoencoders for anomaly detection)
5. Save all trained models to models/
"""

import sys
import argparse
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from src.trainer import ModelTrainer
from src.utils import setup_logging, console, DATA_DIR


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train models for the Hybrid Intelligent Dataset Cleaner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train_models.py
  python train_models.py --training-dir ./my_data
  python train_models.py --no-synthetic

Place your clean reference datasets in data/training/ before running.
If no training data exists, sample datasets will be created automatically.
        """
    )
    
    parser.add_argument(
        '--training-dir',
        type=str,
        default=None,
        help='Directory containing clean training data (default: data/training/)'
    )
    
    parser.add_argument(
        '--no-synthetic',
        action='store_true',
        help='Skip synthetic dirty data generation'
    )
    
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    return parser.parse_args()


def main():
    """Main entry point for training."""
    args = parse_arguments()
    
    # Setup logging
    import logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    setup_logging(log_level=log_level, log_name="trainer")
    
    console.print("")
    console.print("[bold magenta]╔══════════════════════════════════════════════════════════╗[/]")
    console.print("[bold magenta]║     HYBRID INTELLIGENT DATASET CLEANER - TRAINING        ║[/]")
    console.print("[bold magenta]╚══════════════════════════════════════════════════════════╝[/]")
    console.print("")
    
    # Set training directory
    training_dir = Path(args.training_dir) if args.training_dir else None
    
    try:
        # Create trainer and run
        trainer = ModelTrainer(training_data_dir=training_dir)
        results = trainer.train_all(generate_synthetic=not args.no_synthetic)
        
        # Print results
        console.print("")
        if results['classical_ml_trained'] and results['deep_learning_trained']:
            console.print("[bold green]✓ Training completed successfully![/]")
            console.print("")
            console.print("[bold]Trained models saved to:[/]")
            console.print(f"  • Classical ML: models/classical/")
            console.print(f"  • Deep Learning: models/deep_learning/")
            console.print("")
            console.print("[dim]You can now run: python run_cleaner.py <your_file.csv>[/]")
            sys.exit(0)
        else:
            console.print("[yellow]⚠ Training completed with some issues[/]")
            if results['errors']:
                for error in results['errors']:
                    console.print(f"  • {error}")
            sys.exit(1)
            
    except KeyboardInterrupt:
        console.print("\n[yellow]Training interrupted by user[/]")
        sys.exit(130)
    except Exception as e:
        console.print(f"[red]Error during training:[/] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
