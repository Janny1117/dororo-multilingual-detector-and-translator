import pandas as pd
import re
from collections import defaultdict, Counter

try:
    import jieba
    JIEBA_AVAILABLE = True
except:
    JIEBA_AVAILABLE = False
    print("Warning: jieba not available")


class LanguageClassifier:
    def __init__(self, csv_path):
        print("Loading language dataset from csv...")
        self.word_dicts = self._load_csv(csv_path)
        print(f"Loaded {len(self.word_dicts)} languages")

        # Patterns for non-Latin scripts
        self.script_patterns = {
            "Chinese": re.compile(r"[\u4e00-\u9fff]+"),
            "Japanese": re.compile(r"[\u3040-\u30ff]+"),
            "Hindi": re.compile(r"[\u0900-\u097F]+"),
            "Arabic": re.compile(r"[\u0600-\u06FF]+"),
            "Korean": re.compile(r"[\uAC00-\uD7AF]+"),
            "Thai": re.compile(r"[\u0e00-\u0e7f]+"),
            "Bengali": re.compile(r"[\u0980-\u09ff]+"),
            "Tamil": re.compile(r"[\u0b80-\u0bff]+")
        }

    # Load csv and build word dictionaries
    def _load_csv(self, path):
        df = pd.read_csv(path)
        
        # Detect columns in the csv file
        text_col = next((c for c in df.columns if c.lower() in ['text', 'sentence', 'content']), None)
        lang_col = next((c for c in df.columns if c.lower() in ['language', 'lang', 'label']), None)
        
        if not text_col or not lang_col:
            raise ValueError(f"Error: Could not find text/lang columns. Available: {df.columns.tolist()}")
        
        print(f"Using columns: '{text_col}' and '{lang_col}'")
        
        word_dicts = defaultdict(set)
        lang_stats = Counter()
        
        for _, row in df.iterrows():
            lang = str(row[lang_col]).strip()
            text = str(row[text_col]).lower()
            
            # Extract Latin words only
            tokens = re.findall(r'\b[a-z]+\b', text)
            for t in tokens:
                # Skip single letters
                if len(t) > 1:
                    word_dicts[lang].add(t)
            
            lang_stats[lang] += 1

        print(f"\nTop languages in the dataset:")
        for lang, count in lang_stats.most_common(5):
            vocab_size = len(word_dicts[lang])
            print(f"  - {lang}: {count} samples, {vocab_size} unique words")
        
        return dict(word_dicts)

    # Tokenize text into script-specific tokens
    def _tokenize(self, text):
        tokens = []
        
        # Language Pattern: Chinese, Japanese, Hindi, Arabic, Korean, Thai, Bengali, Tamil, or Latin words
        pattern = r"[\u4e00-\u9fff]+|[\u3040-\u30ff]+|[\u0900-\u097F]+|[\u0600-\u06FF]+|[\uAC00-\uD7AF]+|[\u0e00-\u0e7f]+|[\u0980-\u09ff]+|[\u0b80-\u0bff]+|\b[a-zA-Z]+\b"
        
        for match in re.findall(pattern, text):
            # For Chinese (use jieba if available)
            if re.search(r"[\u4e00-\u9fff]", match):
                if JIEBA_AVAILABLE:
                    tokens.extend(jieba.lcut(match))
                else:
                    tokens.extend(list(match))
            # For other non-Latin scripts
            elif re.search(r"[\u3040-\u30ff\u0900-\u097F\u0600-\u06FF\uAC00-\uD7AF\u0e00-\u0e7f\u0980-\u09ff\u0b80-\u0bff]", match):
                tokens.append(match)
            # For Latin (lowercase)
            else:
                tokens.append(match.lower())
        
        return tokens

    # Classification with word counting
    def classify(self, text):
        if not text.strip():
            return {
                "dominant_language": "Unknown",
                "is_mixed": False,
                "languages": {},
                "word_counts": {},
                "total_tokens": 0
            }
        
        tokens = self._tokenize(text)
        
        # Track weighted counts and actual token counts
        weighted_counts = defaultdict(float)
        token_counts = defaultdict(int)
        matched_tokens = defaultdict(list)
        
        for token in tokens:
            # Check if non-Latin script
            is_script = False
            for lang, pattern in self.script_patterns.items():
                if pattern.search(token):
                    weighted_counts[lang] += 1.0
                    token_counts[lang] += 1
                    matched_tokens[lang].append(token)
                    is_script = True
                    break
            
            if is_script:
                continue
            
            # Latin word (check dictionaries)
            if re.match(r'^[a-z]+$', token) and len(token) > 1:
                matched_langs = [lang for lang, vocab in self.word_dicts.items() if token in vocab]
                
                if matched_langs:
                    # Weighted sharing
                    weight = 1.0 / len(matched_langs)
                    
                    for lang in matched_langs:
                        weighted_counts[lang] += weight
                        matched_tokens[lang].append(f"{token}({weight:.2f})")
                    
                    # For token count, give to first matching language
                    token_counts[matched_langs[0]] += 1

        # Calculate percentages of each language
        total_weighted = sum(weighted_counts.values())
        
        if total_weighted == 0:
            return {
                "dominant_language": "Unknown",
                "is_mixed": False,
                "languages": {},
                "word_counts": {},
                "token_counts": {},
                "total_tokens": len(tokens)
            }

        percentages = {lang: v / total_weighted for lang, v in weighted_counts.items()}
        
        # Only show languages more than or equal to 5%
        significant_langs = {k: v for k, v in percentages.items() if v >= 0.05}
        
        # Determine dominant language (most weighted count among significant languages)
        if significant_langs:
            dominant = max(significant_langs.items(), key=lambda x: x[1])[0]
        else:
            dominant = "Unknown"
        
        # If mixed language, 2+ languages more than or equal to 10%
        is_mixed = sum(1 for v in significant_langs.values() if v >= 0.10) > 1

        return {
            "dominant_language": dominant,
            "is_mixed": is_mixed,
            "languages": dict(sorted(significant_langs.items(), key=lambda x: -x[1])),
            "word_counts": {k: v for k, v in weighted_counts.items() if k in significant_langs},
            "token_counts": {k: v for k, v in token_counts.items() if k in significant_langs},
            "matched_tokens": {k: v[:10] for k, v in matched_tokens.items() if k in significant_langs},
            "total_tokens": len(tokens)
        }


# Main
if __name__ == "__main__":
    CSV_PATH = r"C:\Users\User\Downloads\NLP project\nlp_preprocessed_data.csv"
    
    print("Language Classifier")
    print("=" * 70)
    
    try:
        clf = LanguageClassifier(CSV_PATH)
    except Exception as e:
        print(f"\nError loading classifier: {e}")
        exit(1)
    
    print("\nEnter text to detect language (type 'quit' to exit)")
    print("=" * 70)

    while True:
        text = input("\nText: ").strip()
        
        if text.lower() in ['quit', 'exit', 'q']:
            print("Exiting...")
            break
        
        if not text:
            continue

        result = clf.classify(text)

        print(f"\nDetected Language: {result['dominant_language']}")
        print(f"Mixed Language: {result['is_mixed']}")
        print(f"Total Tokens: {result['total_tokens']}")
        
        if result['languages']:
            print("\nLanguage Breakdown:")
            for lang, pct in result['languages'].items():
                bar = "#" * int(pct * 30)
                token_count = result['token_counts'].get(lang, 0)
                print(f"  {lang:12s} [{bar:30s}] {pct*100:5.1f}% ({token_count} tokens)")
        
        print("-" * 70)