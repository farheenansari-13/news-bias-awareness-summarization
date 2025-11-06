"""
News Bias Detection - Batch Processing Script
Processes CSV files containing news articles and detects bias using DistilBERT
"""

import pandas as pd
import os
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm

def load_data(csv_path):
    """Load the news dataset from CSV file."""
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} articles")
    return df

def preprocess_data(df):
    """Combine article_text and content columns, handle missing values."""
    print("Preprocessing data...")
    df['text'] = df['article_text'].fillna(df['content'])
    df = df.dropna(subset=['text'])
    print(f"After preprocessing: {len(df)} articles with valid text")
    return df

def load_bias_model(model_name="najeebY/bias_model_1"):
    """Load the bias detection model and tokenizer."""
    print(f"Loading bias detection model: {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()  # Set to evaluation mode
    print("Model loaded successfully!")
    return tokenizer, model

def detect_bias(text, tokenizer, model):
    """Detect bias in a single text."""
    try:
        tokens = tokenizer(text, truncation=True, padding=True, 
                          max_length=512, return_tensors="pt")
        
        with torch.no_grad():  # Disable gradient computation for inference
            outputs = model(**tokens)
        
        pred = torch.argmax(outputs.logits).item()
        return "unbiased" if pred == 0 else "biased"
    except Exception as e:
        print(f"Error processing text: {str(e)[:100]}")
        return "error"

def process_articles(df, tokenizer, model):
    """Process all articles and detect bias."""
    print("\nDetecting bias in articles...")
    
    # Use tqdm for progress bar
    tqdm.pandas(desc="Processing articles")
    df['predicted_bias'] = df['text'].progress_apply(
        lambda x: detect_bias(x, tokenizer, model)
    )
    
    # Print summary statistics
    bias_counts = df['predicted_bias'].value_counts()
    print("\n" + "="*50)
    print("BIAS DETECTION SUMMARY")
    print("="*50)
    print(bias_counts)
    print(f"\nBiased articles: {bias_counts.get('biased', 0)} ({bias_counts.get('biased', 0)/len(df)*100:.1f}%)")
    print(f"Unbiased articles: {bias_counts.get('unbiased', 0)} ({bias_counts.get('unbiased', 0)/len(df)*100:.1f}%)")
    if 'error' in bias_counts:
        print(f"Errors: {bias_counts.get('error', 0)}")
    print("="*50)
    
    return df

def save_results(df, output_path="news_with_bias.csv"):
    """Save the processed data with bias predictions."""
    print(f"\nSaving results to {output_path}...")
    df.to_csv(output_path, index=False)
    print(f"✅ Done! File saved as {output_path}")

def display_sample_results(df, n=5):
    """Display sample results from the processed data."""
    print("\n" + "="*50)
    print(f"SAMPLE RESULTS (First {n} articles)")
    print("="*50)
    
    sample_df = df[['title', 'source_name', 'predicted_bias']].head(n)
    
    for idx, row in sample_df.iterrows():
        print(f"\n{idx + 1}. {row['title'][:80]}...")
        print(f"   Source: {row['source_name']}")
        print(f"   Bias: {row['predicted_bias'].upper()}")
    
    print("="*50)

def main():
    """Main execution function."""
    # ========== CONFIGURATION ==========
    INPUT_CSV = "C:/Users/User/Downloads/PROJECT/data/509_final_proj.csv"  # Change this to your CSV file path
    OUTPUT_CSV = "news_with_bias.csv"
    MODEL_NAME = "najeebY/bias_model_1"
    # ===================================
    
    print("\n" + "="*50)
    print("NEWS BIAS DETECTION - BATCH PROCESSING")
    print("="*50 + "\n")
    
    try:
        # Step 1: Load data
        df = load_data(INPUT_CSV)
        
        # Step 2: Preprocess data
        df = preprocess_data(df)
        
        # Step 3: Load model
        tokenizer, model = load_bias_model(MODEL_NAME)
        
        # Step 4: Detect bias in all articles
        df = process_articles(df, tokenizer, model)
        
        # Step 5: Save results
        save_results(df, OUTPUT_CSV)
        
        # Step 6: Display sample results
        display_sample_results(df, n=5)
        
        print("\n✅ Process completed successfully!")
        
    except FileNotFoundError:
        print(f"\n❌ Error: Could not find input file '{INPUT_CSV}'")
        print("Please make sure the CSV file exists in the current directory.")
        print(f"Current directory: {os.getcwd()}")
    except Exception as e:
        print(f"\n❌ Error occurred: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()