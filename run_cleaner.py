#!/usr/bin/env python3
"""
Hybrid Intelligent Dataset Cleaner - Main Entry Point

Usage:
    python run_cleaner.py <input_file>
    python run_cleaner.py input.csv
    python run_cleaner.py data.xlsx

The cleaner will:
1. Analyze the dataset
2. Apply rule-based cleaning
3. Use ML for smart imputation
4. Use deep learning for anomaly detection
5. Output cleaned CSV, Excel, and a detailed report
"""

import sys
import argparse
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from src.cleaner import HybridCleaner, CleaningResult
from src.utils import setup_logging, console


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Hybrid Intelligent Dataset Cleaner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_cleaner.py input.csv
  python run_cleaner.py data.xlsx --output-name my_cleaned_data
  python run_cleaner.py dataset.csv --no-ml --no-dl

For more information, see the README.md file.
        """
    )
    
    parser.add_argument(
        'input_file',
        type=str,
        help='Path to input CSV or Excel file'
    )
    
    parser.add_argument(
        '-o', '--output-name',
        type=str,
        default=None,
        help='Base name for output files (default: auto-generated)'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Directory for output files (default: reports/)'
    )
    
    parser.add_argument(
        '--no-rules',
        action='store_true',
        help='Disable rule-based cleaning'
    )
    
    parser.add_argument(
        '--no-ml',
        action='store_true',
        help='Disable classical ML processing'
    )
    
    parser.add_argument(
        '--no-dl',
        action='store_true',
        help='Disable deep learning processing'
    )
    
    parser.add_argument(
        '--no-report',
        action='store_true',
        help='Disable report generation'
    )
    
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_arguments()
    
    # Setup logging
    import logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    setup_logging(log_level=log_level, log_name="cleaner")
    
    # Validate input file
    input_path = Path(args.input_file)
    if not input_path.exists():
        console.print(f"[red]Error:[/] File not found: {input_path}")
        sys.exit(1)
    
    if input_path.suffix.lower() not in {'.csv', '.xlsx', '.xls'}:
        console.print(f"[red]Error:[/] Unsupported file type: {input_path.suffix}")
        console.print("Supported formats: CSV (.csv), Excel (.xlsx, .xls)")
        sys.exit(1)
    
    # Build configuration
    config = {
        'apply_rules': not args.no_rules,
        'apply_ml': not args.no_ml,
        'apply_dl': not args.no_dl,
        'generate_report': not args.no_report
    }
    
    # Set output directory
    output_dir = Path(args.output_dir) if args.output_dir else None
    
    # Create cleaner and run
    try:
        cleaner = HybridCleaner(config=config, output_dir=output_dir)
        result = cleaner.clean_file(
            str(input_path),
            output_name=args.output_name
        )
        
        if result.success:
            console.print("")
            console.print("[bold green]✓ Cleaning completed successfully![/]")
            console.print("")
            console.print("[bold]Output files:[/]")
            console.print(f"  • CSV: {result.cleaned_csv_path}")
            console.print(f"  • Excel: {result.cleaned_excel_path}")
            if result.report_path:
                console.print(f"  • Report: {result.report_path}")
            sys.exit(0)
        else:
            console.print(f"[red]✗ Cleaning failed:[/] {result.error_message}")
            sys.exit(1)
            
    except KeyboardInterrupt:
        console.print("\n[yellow]Cleaning interrupted by user[/]")
        sys.exit(130)
    except Exception as e:
        console.print(f"[red]Error:[/] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
