from flask import Flask, render_template, request, jsonify, send_file
import PyPDF2
from hybrid_classifier import LanguageClassifier
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
import torch
import re
import io
import os
import sys
import traceback

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

m2m_model = None
m2m_tokenizer = None

# Load Language Classifier
CSV_PATH = "nlp_preprocessed_data.csv"
print(f"Loading language classifier from {CSV_PATH}...")

if not os.path.exists(CSV_PATH):
    print(f"ERROR: {CSV_PATH} not found!")
    sys.exit(1)

try:
    clf = LanguageClassifier(CSV_PATH)
    print("Classifier loaded successfully!")
except Exception as e:
    print(f"Failed to load classifier: {e}")
    traceback.print_exc()
    sys.exit(1)

# Load M2M100 Model
print("Loading M2M100 translation model...")
try:
    m2m_tokenizer = M2M100Tokenizer.from_pretrained("facebook/m2m100_418M")
    print("Tokenizer loaded")
    m2m_model = M2M100ForConditionalGeneration.from_pretrained("facebook/m2m100_418M")
    print("M2M100 model loaded successfully!")
except Exception as e:
    print(f"Error loading M2M100: {e}")
    traceback.print_exc()

print("=" * 50)
print("APPLICATION STARTUP COMPLETE")
print("=" * 50)

# Language mappings
CLASSIFIER_TO_M2M = {
    "English": "en", "Chinese": "zh", "Hindi": "hi", "Spanish": "es",
    "French": "fr", "Arabic": "ar", "Bengali": "bn", "Portuguese": "pt","Portugese": "pt",
    "Russian": "ru", "Japanese": "ja", "German": "de", "Malay": "ms",
    "Indonesian": "id", "Tamil": "ta", "Thai": "th", "Turkish": "tr",
    "Korean": "ko", "Dutch": "nl", "Swedish": "sv", "Polish": "pl"
}

SUPPORTED_LANGUAGES = [
    "English", "Chinese", "Hindi", "Spanish", "French", "Arabic", 
    "Bengali", "Portuguese", "Russian", "Japanese", "German", 
    "Malay", "Indonesian", "Tamil", "Thai", "Turkish", "Korean"
]

def extract_text_from_pdf(file):
    try:
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text.strip()
    except Exception as e:
        return f"Error reading PDF: {e}"

def segment_by_language(text):
    segments = []
    current_text = ""
    current_lang = None
    
    i = 0
    while i < len(text):
        char = text[i]
        
        if re.match(r'[\u4e00-\u9fff]', char):
            char_lang = 'zh'
        elif re.match(r'[\u3040-\u309f\u30a0-\u30ff]', char):
            char_lang = 'ja'
        elif re.match(r'[\uac00-\ud7af]', char):
            char_lang = 'ko'
        elif re.match(r'[\u0600-\u06ff]', char):
            char_lang = 'ar'
        elif re.match(r'[\u0400-\u04ff]', char):
            char_lang = 'ru'
        elif re.match(r'[\u0e00-\u0e7f]', char):
            char_lang = 'th'
        elif re.match(r'[a-zA-Z]', char):
            char_lang = 'en'
        else:
            current_text += char
            i += 1
            continue
        
        if current_lang and char_lang != current_lang and current_text.strip():
            segments.append((current_text.strip(), current_lang))
            current_text = char
            current_lang = char_lang
        else:
            current_text += char
            if not current_lang:
                current_lang = char_lang
        
        i += 1
    
    if current_text.strip():
        segments.append((current_text.strip(), current_lang if current_lang else 'en'))
    
    return segments

def translate_text(text, src_lang_code, tgt_lang_code):
    try:
        segments = segment_by_language(text)
        translated_parts = []
        
        for chunk_text, chunk_lang in segments:
            if not chunk_text.strip():
                continue
            
            if chunk_lang == tgt_lang_code:
                translated_parts.append(chunk_text)
                continue
            
            m2m_tokenizer.src_lang = chunk_lang
            
            encoded = m2m_tokenizer(
                chunk_text,
                return_tensors="pt",
                max_length=512,
                truncation=True,
                padding=True
            )
            
            with torch.no_grad():
                generated_tokens = m2m_model.generate(
                    **encoded,
                    forced_bos_token_id=m2m_tokenizer.get_lang_id(tgt_lang_code),
                    max_length=512,
                    num_beams=5,
                    length_penalty=1.2,
                    early_stopping=True,
                    no_repeat_ngram_size=3
                )
            
            translated = m2m_tokenizer.batch_decode(
                generated_tokens,
                skip_special_tokens=True
            )[0]
            
            translated_parts.append(translated.strip())
        
        final_translation = ' '.join(translated_parts)
        final_translation = final_translation.replace('<unk>', '')
        final_translation = re.sub(r'\s+', ' ', final_translation).strip()
        
        return final_translation
    except Exception as e:
        return f"Translation Error: {str(e)}"

def get_chatbot_response(message):
    msg_lower = message.lower()
    
    if any(word in msg_lower for word in ['what is', 'what does', 'about this', 'explain this', 'describe this', 'project', 'system']):
        return """About This Project

This is a Multilingual Detection & Translation System that can:

- Detect language of any text (22 languages are supported)
- Translate between 16+ languages
- Handle mixed-language documents
- Process PDF files which allow users to upload and translate entire documents

Key Features:
- Hybrid language classification
- Mixed-language support
- PDF processing with Unicode
- Intelligent Q&A system"""
        
    elif any(phrase in msg_lower for phrase in ['how to use', 'how do i use', 'how to translate', 'want to translate', 'need to translate', 'tutorial', 'guide']):
        return """How to Use This System?

We have 2 types of translation:

Text Translation:
1. Go to "Text Translation" tab
2. Paste your text in the text box
3. Select target language from dropdown menu
4. Click "Translate" button
5. View the result immediately

PDF Translation:
1. Go to "PDF Translation" tab
2. Upload your PDF file
3. Click "Detect Language" button first
4. Select target language from dropdown menu
5. Click "Translate Document"
6. Download as TXT file

The translated file can be downloaded in TXT formats."""
        
    elif 'mixed' in msg_lower or 'multiple language' in msg_lower or 'multilingual' in msg_lower:
        return """Mixed-Language Translation

We can translate text that has multiple languages mixed together.

Example:
Input: "I love 三明治 because it's delicious"
Output (Translate to English): "I love sandwich because it's delicious"

How it works:
1. Detects each language in your text
2. Translates each part separately
3. Combines into one smooth translation
4. Preserves original meaning and context"""
        
    elif 'technology' in msg_lower or 'technical' in msg_lower or 'algorithm' in msg_lower or 'how does it work' in msg_lower:
        return """How It Works?

Domain Language Detection:
- Hybrid Classifier (combines ML and NLP rules)
- TF-IDF vectorization
- Character n-grams analysis
- Trained on 22,001 text samples
- Supports 22 languages

Translation Engine:
- M2M100 Model by Facebook AI
- 418M parameters (large model)
- Supports 100+ language pairs
- Character-level segmentation for mixed text
- Beam search decoding for quality

Technology Stack:
Python, Transformers, Flask, PyTorch, PyPDF2

Feature:
We split the mixed-language text by character scripts for accurate translation."""
        
    elif 'language' in msg_lower and ('support' in msg_lower or 'available' in msg_lower or 'which' in msg_lower or 'what' in msg_lower):
        return """Supported Languages

We support 17 languages for translation:

Asian Languages:
- Chinese
- Japanese
- Korean
- Hindi
- Bengali
- Tamil
- Thai
- Malay
- Indonesian

European Languages:
- English
- Spanish
- French
- German
- Portuguese
- Russian

Middle Eastern Languages:
- Arabic
- Turkish

Domain Language Detection:
We can detect 22 languages including Dutch, Swedish, Polish, Russian, etc.

Special Feature:
Mixed-language support (e.g., Chinese + English translate to Japanese)"""
        
    elif 'pdf' in msg_lower or 'document' in msg_lower or 'file' in msg_lower or 'upload' in msg_lower:
        return """PDF Processing Feature

What you can upload:
- PDF files (.pdf) in any language

What will the system do:
1. Extract all text from your PDF
2. Automatically detect the language(s)
3. Translate to your chosen language
4. Provide downloadable result

How to use:
1. Go to "PDF Translation" tab
2. Click "Upload PDF" button
3. Select your PDF file
4. Click "Detect Language"
5. Choose target language
6. Click "Translate Document"
7. Download as TXT file

Try it now by clicking the "PDF Translation" tab in the navigation."""
        
    elif any(phrase in msg_lower for phrase in ['what can you', 'what do you', 'can you help', 'help me']):
        return """Hi, I'm Your Project Information Assistant

I can help you with:

Information:
- Explain what this system does
- Show you how to use it
- List supported languages

Guidance:
- How to translate text
- How to process PDFs
- How to download results

Technical Details:
- How the system works
- Translation quality and accuracy
- Troubleshooting problems

Try asking:
- "How do I translate text?"
- "What languages are supported?"
- "How do I upload a PDF?"

So, what would you like to know?"""
    
    else:
        return """Welcome! I'm here to help

I can answer questions about:

1. What this project does (system features)
2. How to use it (step-by-step guides)
3. Supported languages (16+ languages)
4. PDF processing (upload and translate)
5. Mixed languages (handle multiple languages)
6. Technology (how it works)

Quick Start Guide:
- Text Translation: Paste and translate instantly
- PDF Translation: Upload PDF files

Try asking me:
- "How do I translate my text?"
- "What languages are supported?"
- "How do I upload a PDF?"
- "What is mixed-language translation?"

So, what would you like to know?"""

@app.route('/health')
def health_check():
    """Health check endpoint for monitoring"""
    # Check if models are actually loaded and ready
    if m2m_model is None or m2m_tokenizer is None or clf is None:
        return jsonify({
            'status': 'initializing',
            'models_loaded': False,
            'message': 'Models still loading'
        }), 503  # Service Unavailable
    
    return jsonify({
        'status': 'healthy',
        'models_loaded': True
    }), 200

@app.route('/')
def home():
    return render_template('text_translation.html', languages=SUPPORTED_LANGUAGES)

@app.route('/text-translation')
def text_translation():
    return render_template('text_translation.html', languages=SUPPORTED_LANGUAGES)

@app.route('/pdf-translation')
def pdf_translation():
    return render_template('pdf_translation.html', languages=SUPPORTED_LANGUAGES)

@app.route('/chatbot')
def chatbot_page():
    return render_template('chatbot.html')

@app.route('/api/translate-text', methods=['POST'])
def api_translate_text():
    try:
        data = request.json
        text = data.get('text', '')
        target_lang = data.get('target_lang', 'English')
        
        if not text or len(text) < 10:
            return jsonify({'error': 'Please enter at least 10 characters'}), 400
        
        result = clf.classify(text)
        src_lang_name = result["dominant_language"]
        src_code = CLASSIFIER_TO_M2M.get(src_lang_name)
        tgt_code = CLASSIFIER_TO_M2M.get(target_lang)
        
        print(f"Detected language: {src_lang_name}")
        print(f"Source code: {src_code}")
        print(f"Target language: {target_lang}")
        print(f"Target code: {tgt_code}")
        
        if not src_code or not tgt_code:
            # ADDED: Better error message
            return jsonify({
                'error': f'Language pair not supported. Detected: {src_lang_name} ({src_code}), Target: {target_lang} ({tgt_code})'
            }), 400
        
        translated = translate_text(text, src_code, tgt_code)
        return jsonify({'translated_text': translated})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/detect-pdf', methods=['POST'])
def api_detect_pdf():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        text = extract_text_from_pdf(file)
        if not text or len(text) < 10:
            return jsonify({'error': 'Could not extract text from PDF'}), 400
        
        result = clf.classify(text)
        dominant_lang = result["dominant_language"]
        
        sorted_languages = sorted(result["languages"].items(), key=lambda x: x[1], reverse=True)
        
        lang_dist = []
        for lang, percentage in sorted_languages:
            lang_dist.append({
                'language': lang,
                'percentage': percentage * 100
            })
        
        text_preview = text[:1000] if len(text) > 1000 else text
        
        return jsonify({
            'dominant_language': dominant_lang,
            'total_characters': len(text),
            'language_distribution': lang_dist,
            'text_preview': text_preview,
            'full_text': text
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/translate-pdf', methods=['POST'])
def api_translate_pdf():
    try:
        data = request.json
        full_text = data.get('full_text', '')
        src_lang = data.get('src_lang', '')
        target_lang = data.get('target_lang', 'English')
        
        if not full_text:
            return jsonify({'error': 'No text to translate'}), 400
        
        src_code = CLASSIFIER_TO_M2M.get(src_lang)
        tgt_code = CLASSIFIER_TO_M2M.get(target_lang)
        
        if not src_code or not tgt_code:
            return jsonify({'error': 'Language pair not supported'}), 400
        
        translated = translate_text(full_text, src_code, tgt_code)
        return jsonify({'translated_text': translated})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/download-txt', methods=['POST'])
def api_download_txt():
    """Download translated text as TXT file"""
    try:
        data = request.json
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'No text to download'}), 400
        
        # Create TXT file in memory
        txt_buffer = io.BytesIO()
        txt_buffer.write(text.encode('utf-8'))
        txt_buffer.seek(0)
        
        return send_file(
            txt_buffer,
            mimetype='text/plain',
            as_attachment=True,
            download_name='translated.txt'
        )
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/chatbot', methods=['POST'])
def api_chatbot():
    try:
        data = request.json
        message = data.get('message', '')
        
        if not message:
            return jsonify({'response': 'Please enter a question.'}), 400
        
        response = get_chatbot_response(message)
        return jsonify({'response': response})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("\nStarting Flask server...")
    print("Access at: http://0.0.0.0:6060")
    app.run(host='0.0.0.0', port=6060, debug=False)