"""
Main script to run Agricultural QA System Evaluation with command-line arguments
"""

import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import json

# Import custom modules
from agricultural_qa_system import (
    AgriculturalQADataProcessor,
    FastAgriculturalQASystem,
    TripletQASystem,
    SingleSegmentQASystem,
    TwoSegmentQASystem,
    FastBaselineModels
)
from evaluation_framework import FastEvaluationFramework

def load_data(data_path="../cleaned_data/AgroQA_CN_df.csv"):
    """Load and prepare data"""
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path, index_col=0)
    print(f"Data loaded: {len(df)} records")
    
    # Build different input formats
    print("Building input formats...")
    df["triplet_input"] = df.apply(AgriculturalQADataProcessor.build_triplet_input, axis=1)
    df["two_segment_input"] = df.apply(AgriculturalQADataProcessor.build_two_segment_input, axis=1)
    df["single_input"] = df.apply(AgriculturalQADataProcessor.build_single_input, axis=1)
    
    return df

def train_test_split_data(df, test_size=0.2):
    """Split data into train and test sets"""
    print(f"Splitting data (test_size={test_size})...")
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=42,
        stratify=df['Question_type']
    )
    print(f"Train set: {len(train_df)} records")
    print(f"Test set: {len(test_df)} records")
    return train_df, test_df

def evaluate_normal_model(train_df, test_df, sample_size=300):
    """Evaluate the normal (baseline) QA system"""
    print(f"\n{'='*60}")
    print("Evaluating Normal Model (Baseline)")
    print('='*60)
    
    # Build baseline system
    baseline_system = FastAgriculturalQASystem()
    baseline_system.build_retrieval_system_fast(train_df, sample_fraction=0.5)
    
    # Initialize baseline models
    baseline_models = FastBaselineModels(train_df)
    
    # Initialize evaluator
    evaluator = FastEvaluationFramework(
        baseline_system,
        baseline_models,
        test_df,
        question_col='Question'
    )
    
    # Run evaluation
    results = evaluator.evaluate_all_baselines_fast(sample_size=min(sample_size, len(test_df)))
    
    # Create results table
    results_table = evaluator.create_results_table()
    results_table['System'] = 'Normal_Model'
    
    return evaluator, results_table, results

def evaluate_single_segment_model(train_df, test_df, sample_size=300):
    """Evaluate single segment (question only) model"""
    print(f"\n{'='*60}")
    print("Evaluating Single Segment Model (Question only)")
    print('='*60)
    
    # Initialize system
    qa_system = SingleSegmentQASystem(train_df)
    
    # Initialize baseline models
    baseline_models = FastBaselineModels(train_df)
    
    # Initialize evaluator
    evaluator = FastEvaluationFramework(
        qa_system, 
        baseline_models, 
        test_df,
        question_col="single_input"
    )
    
    # Run evaluation
    results = evaluator.evaluate_all_baselines_fast(sample_size=min(sample_size, len(test_df)))
    
    # Create results table
    results_table = evaluator.create_results_table()
    results_table['System'] = 'One_Segment_Model'
    
    return evaluator, results_table, results

def evaluate_two_segment_model(train_df, test_df, sample_size=300):
    """Evaluate two segment (crop + question) model"""
    print(f"\n{'='*60}")
    print("Evaluating Two Segment Model (Crop + Question)")
    print('='*60)
    
    # Initialize system
    qa_system = TwoSegmentQASystem(train_df)
    
    # Initialize baseline models
    baseline_models = FastBaselineModels(train_df)
    
    # Initialize evaluator
    evaluator = FastEvaluationFramework(
        qa_system, 
        baseline_models, 
        test_df,
        question_col="two_segment_input"
    )
    
    # Run evaluation
    results = evaluator.evaluate_all_baselines_fast(sample_size=min(sample_size, len(test_df)))
    
    # Create results table
    results_table = evaluator.create_results_table()
    results_table['System'] = 'Two_Segment_Model'
    
    return evaluator, results_table, results

def evaluate_three_segment_model(train_df, test_df, sample_size=300):
    """Evaluate three segment (crop + disease + question) model"""
    print(f"\n{'='*60}")
    print("Evaluating Three Segment Model (Crop + Disease + Question)")
    print('='*60)
    
    # Initialize system
    qa_system = TripletQASystem(train_df)
    
    # Initialize baseline models
    baseline_models = FastBaselineModels(train_df)
    
    # Initialize evaluator
    evaluator = FastEvaluationFramework(
        qa_system, 
        baseline_models, 
        test_df,
        question_col="triplet_input"
    )
    
    # Run evaluation
    results = evaluator.evaluate_all_baselines_fast(sample_size=min(sample_size, len(test_df)))
    
    # Create results table
    results_table = evaluator.create_results_table()
    results_table['System'] = 'Three_Segment_Model'
    
    return evaluator, results_table, results

def format_results_for_combined_table(evaluator, results_table, system_name):
    """Format results for the combined output table"""
    # Extract the OUR_SYSTEM row results
    our_system_row = results_table[results_table['Method'] == 'OUR_SYSTEM']
    
    if our_system_row.empty:
        # Create default values if OUR_SYSTEM not found
        return {
            'Method': system_name,
            'Strict_Accuracy': 0.0,
            'Relaxed_Accuracy': 0.0,
            'Semantic_Similarity': 0.0,
            'BLEU': 0.0,
            'ROUGE-1': 0.0,
            'ROUGE-2': 0.0,
            'ROUGE-L': 0.0,
            'Retrieval_Success': 0.0,
            'Answer_Quality': 0.0,
            'Avg_Response_Time_ms': 0.0
        }
    
    # Convert string values to float
    return {
        'Method': system_name,
        'Strict_Accuracy': float(our_system_row['Strict_Accuracy'].iloc[0]),
        'Relaxed_Accuracy': float(our_system_row['Relaxed_Accuracy'].iloc[0]),
        'Semantic_Similarity': float(our_system_row['Semantic_Similarity'].iloc[0]),
        'BLEU': float(our_system_row['BLEU'].iloc[0]),
        'ROUGE-1': float(our_system_row['ROUGE-1'].iloc[0]),
        'ROUGE-2': float(our_system_row['ROUGE-2'].iloc[0]),
        'ROUGE-L': float(our_system_row['ROUGE-L'].iloc[0]),
        'Retrieval_Success': float(our_system_row['Retrieval_Success'].iloc[0]),
        'Answer_Quality': float(our_system_row['Answer_Quality'].iloc[0]),
        'Avg_Response_Time_ms': float(our_system_row['Avg_Response_Time_ms'].iloc[0])
    }

def main():
    """Main function with command-line arguments"""
    parser = argparse.ArgumentParser(description='Agricultural QA System Evaluation')
    parser.add_argument('--model', type=str, choices=['normal', 'single', 'double', 'three', 'all'],
                       default='all', help='Model to evaluate: normal, single, double, three, or all')
    parser.add_argument('--data_path', type=str, 
                       default="../cleaned_data/AgroQA_CN_df.csv",
                       help='Path to data file')
    parser.add_argument('--test_size', type=float, default=0.2,
                       help='Test set size fraction')
    parser.add_argument('--sample_size', type=int, default=300,
                       help='Evaluation sample size')
    parser.add_argument('--output', type=str, default=None,
                       help='Output file path for results (JSON format)')
    parser.add_argument('--no_baselines', action='store_true',
                       help='Skip baseline evaluations (only show our system)')
    
    args = parser.parse_args()
    
    print("Agricultural QA System Evaluation")
    print("="*60)
    print(f"Model: {args.model}")
    print(f"Data path: {args.data_path}")
    print(f"Test size: {args.test_size}")
    print(f"Sample size: {args.sample_size}")
    print("="*60)
    
    # Load data
    df = load_data(args.data_path)
    
    # Split data
    train_df, test_df = train_test_split_data(df, args.test_size)
    
    results_data = []
    evaluation_results = {}
    
    # Evaluate selected model(s)
    if args.model in ['normal', 'all']:
        normal_evaluator, normal_table, normal_results = evaluate_normal_model(
            train_df, test_df, args.sample_size
        )
        if args.no_baselines:
            # Show only our system results
            our_system_results = normal_table[normal_table['Method'] == 'OUR_SYSTEM']
            print("\nNormal Model Results (Our System Only):")
            print(our_system_results.to_string(index=False))
        else:
            print("\nNormal Model Results (All Baselines):")
            print(normal_table.to_string(index=False))
        
        results_data.append(format_results_for_combined_table(normal_evaluator, normal_table, 'Normal_Model'))
        evaluation_results['normal'] = {
            'detailed_table': normal_table.to_dict(orient='records'),
            'raw_results': normal_results
        }
    
    if args.model in ['single', 'all']:
        single_evaluator, single_table, single_results = evaluate_single_segment_model(
            train_df, test_df, args.sample_size
        )
        if args.no_baselines:
            our_system_results = single_table[single_table['Method'] == 'OUR_SYSTEM']
            print("\nSingle Segment Model Results (Our System Only):")
            print(our_system_results.to_string(index=False))
        else:
            print("\nSingle Segment Model Results (All Baselines):")
            print(single_table.to_string(index=False))
        
        results_data.append(format_results_for_combined_table(single_evaluator, single_table, 'One_Segment_Model'))
        evaluation_results['single'] = {
            'detailed_table': single_table.to_dict(orient='records'),
            'raw_results': single_results
        }
    
    if args.model in ['double', 'all']:
        two_evaluator, two_table, two_results = evaluate_two_segment_model(
            train_df, test_df, args.sample_size
        )
        if args.no_baselines:
            our_system_results = two_table[two_table['Method'] == 'OUR_SYSTEM']
            print("\nTwo Segment Model Results (Our System Only):")
            print(our_system_results.to_string(index=False))
        else:
            print("\nTwo Segment Model Results (All Baselines):")
            print(two_table.to_string(index=False))
        
        results_data.append(format_results_for_combined_table(two_evaluator, two_table, 'Two_Segment_Model'))
        evaluation_results['two_segment'] = {
            'detailed_table': two_table.to_dict(orient='records'),
            'raw_results': two_results
        }
    
    if args.model in ['three', 'all']:
        three_evaluator, three_table, three_results = evaluate_three_segment_model(
            train_df, test_df, args.sample_size
        )
        if args.no_baselines:
            our_system_results = three_table[three_table['Method'] == 'OUR_SYSTEM']
            print("\nThree Segment Model Results (Our System Only):")
            print(our_system_results.to_string(index=False))
        else:
            print("\nThree Segment Model Results (All Baselines):")
            print(three_table.to_string(index=False))
        
        results_data.append(format_results_for_combined_table(three_evaluator, three_table, 'Three_Segment_Model'))
        evaluation_results['three_segment'] = {
            'detailed_table': three_table.to_dict(orient='records'),
            'raw_results': three_results
        }
    
    # Create combined results DataFrame
    if results_data:
        combined_df = pd.DataFrame(results_data)
        
        print("\n" + "="*60)
        print("COMBINED SYSTEM RESULTS")
        print("="*60)
        print(combined_df.to_string(index=False))
        
        # Save to CSV
        combined_df.to_csv("comprehensive_results.csv", index=False)
        print("\nCombined results saved to 'comprehensive_results.csv'")
        
        # Save detailed results if output path specified
        if args.output:
            output_data = {
                'evaluation_settings': {
                    'model': args.model,
                    'data_path': args.data_path,
                    'test_size': args.test_size,
                    'sample_size': args.sample_size,
                    'no_baselines': args.no_baselines
                },
                'test_set_info': {
                    'total_size': len(test_df),
                    'train_size': len(train_df)
                },
                'combined_results': combined_df.to_dict(orient='records'),
                'detailed_results': evaluation_results
            }
            
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, ensure_ascii=False, indent=2)
            print(f"Detailed results saved to '{args.output}'")
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETE!")
    print("="*60)

if __name__ == "__main__":
    main()