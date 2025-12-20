#!/usr/bin/env python3
"""
Test the model with examples from test.txt

Usage:
    python test_model.py [--file test.txt]
"""
import argparse
import sys
from pathlib import Path
from detect_ai import load_artifacts, predict_texts

def parse_test_file(file_path: str) -> list:
    """Parse test.txt file and extract test cases."""
    test_cases = []
    current_category = "Unknown"
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                if line.startswith('#') and ('should be' in line.lower() or '=' in line):
                    if 'SHORT HUMAN' in line.upper():
                        current_category = "Short Human"
                    elif 'ESL' in line.upper():
                        current_category = "ESL Human"
                    elif 'PERFECT AI' in line.upper() or 'ACADEMIC' in line.upper():
                        current_category = "AI"
                    elif 'EDGE CASES' in line.upper():
                        if 'FORMAL HUMAN' in line.upper():
                            current_category = "Formal Human"
                        elif 'CREATIVE' in line.upper():
                            current_category = "Creative"
                        else:
                            current_category = "Edge Case"
                continue
            
            test_cases.append((line, current_category))
    
    return test_cases

def main():
    parser = argparse.ArgumentParser(description='Test model with examples from test.txt')
    parser.add_argument('--file', default='test.txt', help='Path to test file')
    args = parser.parse_args()
    
    print("Loading model artifacts...")
    try:
        vec, mdl, meta = load_artifacts()
        print(f"✓ Model loaded: {meta.get('model_name', 'Unknown')}")
        print(f"  Threshold: {meta.get('threshold', 'N/A'):.4f}" if meta.get('threshold') else "  Threshold: N/A")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        sys.exit(1)
    
    test_file = Path(args.file)
    if not test_file.exists():
        print(f"✗ Test file not found: {test_file}")
        sys.exit(1)
    
    print(f"\nParsing test file: {test_file}")
    test_cases = parse_test_file(str(test_file))
    print(f"✓ Found {len(test_cases)} test cases\n")
    
    print("=" * 80)
    print("TEST RESULTS")
    print("=" * 80)
    
    results = []
    for text, category in test_cases:
        df = predict_texts([text], vec=vec, mdl=mdl, meta=meta, length_aware=True)
        result = df.iloc[0]
        pred = result['pred_name']
        score = result['score_ai']
        
        expected = "Human" if "Human" in category or "ESL" in category else "AI"
        if "Creative" in category or "Edge Case" in category:
            expected = "?"
        
        status = "✅" if (expected == "?" or pred == expected) else "❌"
        results.append({
            'text': text,
            'category': category,
            'expected': expected,
            'predicted': pred,
            'score': score,
            'status': status
        })
        
        print(f"{status} [{category:20}] Score: {score:.4f} → {pred:5}")
        if len(text) < 80:
            print(f"     '{text}'")
        else:
            print(f"     '{text[:77]}...'")
        if expected != "?" and pred != expected:
            print(f"     ⚠ Expected: {expected}, Got: {pred}")
        print()
    
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    categories = {}
    for r in results:
        cat = r['category']
        if cat not in categories:
            categories[cat] = {'total': 0, 'correct': 0}
        categories[cat]['total'] += 1
        if r['expected'] != "?" and r['predicted'] == r['expected']:
            categories[cat]['correct'] += 1
    
    for cat, stats in categories.items():
        if stats['total'] > 0:
            correct_pct = 100 * stats['correct'] / stats['total']
            print(f"{cat:20}: {stats['correct']}/{stats['total']} correct ({correct_pct:.1f}%)")
    
    total_with_expected = sum(1 for r in results if r['expected'] != "?")
    correct_total = sum(1 for r in results if r['expected'] != "?" and r['predicted'] == r['expected'])
    if total_with_expected > 0:
        overall_accuracy = 100 * correct_total / total_with_expected
        print(f"\nOverall Accuracy: {correct_total}/{total_with_expected} ({overall_accuracy:.1f}%)")
    
    print("=" * 80)

if __name__ == '__main__':
    main()
