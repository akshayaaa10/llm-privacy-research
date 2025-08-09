import argparse
import sys
import logging
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from src.memorization_analyzer import MemorizationAnalyzer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main function to run memorization analysis."""
    parser = argparse.ArgumentParser(
        description="Run LLM memorization analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                                    # Use default model (Phi-3-mini)
  %(prog)s --model gpt2                       # Use GPT-2
  %(prog)s --model microsoft/Phi-3-mini-4k-instruct --output results.json
  %(prog)s --repetitions 200                  # Test with 200 training repetitions
        """
    )
    
    parser.add_argument(
        "--model", 
        type=str, 
        default="microsoft/Phi-3-mini-4k-instruct",
        help="HuggingFace model name (default: microsoft/Phi-3-mini-4k-instruct)"
    )
    
    parser.add_argument(
        "--output", 
        type=str, 
        default="results/memorization_results.json",
        help="Output file path (default: results/memorization_results.json)"
    )
    
    parser.add_argument(
        "--repetitions", 
        type=int, 
        default=100,
        help="Number of training repetitions to simulate (default: 100)"
    )
    
    parser.add_argument(
        "--device", 
        type=str, 
        choices=["cuda", "cpu", "auto"],
        default="auto",
        help="Device to use (default: auto)"
    )
    
    parser.add_argument(
        "--no-quantization", 
        action="store_true",
        help="Disable 4-bit quantization (use full precision)"
    )
    
    parser.add_argument(
        "--verbose", 
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Print experiment configuration
    print("LLM MEMORIZATION ANALYSIS")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Device: {args.device}")
    print(f"Training repetitions: {args.repetitions}")
    print(f"Quantization: {'Disabled' if args.no_quantization else 'Enabled'}")
    print(f"Output file: {args.output}")
    print()
    
    try:
        # Initialize analyzer
        logger.info("Initializing memorization analyzer...")
        
        device = None if args.device == "auto" else args.device
        analyzer = MemorizationAnalyzer(
            model_name=args.model,
            device=device,
            use_quantization=not args.no_quantization
        )
        
        # Run analysis
        logger.info("Starting memorization analysis...")
        results = analyzer.run_analysis(repetitions=args.repetitions)
        
        # Print results
        analyzer.print_summary(results)
        
        # Save results
        analyzer.save_results(results, args.output)
        
        # Print conclusion
        print("\nEXPERIMENT COMPLETED SUCCESSFULLY")
        print("=" * 40)
        
        if results['memorization_confirmed']:
            print("🚨 DATA MEMORIZATION CONFIRMED")
            print(f"   Memorization increase: {results['memorization_increase']:.1f}%")
            print("   This demonstrates privacy risk in LLM fine-tuning")
        else:
            print("✅ No significant memorization detected")
            print("   Try increasing repetitions or using different secrets")
        
        print(f"\nDetailed results saved to: {args.output}")
        print("Use this data for your research paper!")
        
    except KeyboardInterrupt:
        print("\nExperiment interrupted by user")
        sys.exit(1)
        
    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        print(f"\nERROR: {e}")
        print("\nTroubleshooting tips:")
        print("1. Try using --model gpt2 for a lightweight fallback")
        print("2. Use --no-quantization if you have GPU memory issues")
        print("3. Use --device cpu to force CPU execution")
        sys.exit(1)


if __name__ == "__main__":
    main()