import streamlit as st
import time
from datetime import datetime

# Initialize session state BEFORE page config
DEFAULT_SESSION_STATE = {
    "authenticated": False,
    "auth_page": "welcome",
    "guest_mode": False,
    "user": None,
    "history": [],
    "vector_store": None,
    "document_text": "",
    "last_activity": time.time(),
    "feedback_given": set(),
    "current_doc_id": None,
    "doc_list_refresh": False,
    "transcribed_text": "",
    "audio_transcribed_text": ""
}

# Initialize all session state variables
for key, value in DEFAULT_SESSION_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value

# Set page config after session state initialization
st.set_page_config(
    page_title="Smart Document Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)
from huggingface_hub import InferenceClient

from deep_translator import GoogleTranslator
import tiktoken
import pdfplumber
import requests
import os
import json
import pickle
from gtts import gTTS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
try:
    from langchain.vectorstores import FAISS
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    st.warning("⚠️ FAISS not installed. Vector search will use fallback method.")
import numpy as np
from dotenv import load_dotenv
from collections import defaultdict, deque
import tempfile
import base64
import io
import wave
import pyaudio
import threading
from pydub import AudioSegment
import speech_recognition as sr
from audio_recorder_streamlit import audio_recorder
import bcrypt
import uuid
from sqlalchemy import create_engine, Column, Integer, String, LargeBinary, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy import desc

# --- Database Setup ---
Base = declarative_base()

class User(Base):
    __tablename__ = 'users'
    id = Column(Integer, primary_key=True)
    username = Column(String(50), unique=True)
    password_hash = Column(String(100))
    email = Column(String(100))
    created_at = Column(DateTime, default=datetime.utcnow)

class Document(Base):
    __tablename__ = 'documents'
    id = Column(String(50), primary_key=True)
    user_id = Column(Integer)
    document_type = Column(String(20))
    content = Column(LargeBinary)  # Store vector embeddings
    text_content = Column(LargeBinary)  # Original text
    created_at = Column(DateTime, default=datetime.utcnow)
    title = Column(String(100))

# Create SQLite database
engine = create_engine('sqlite:///multimodal_ai.db', echo=False)
Base.metadata.create_all(engine)
Session = sessionmaker(bind=engine)

# --- Configuration ---
# Load environment variables
load_dotenv()

# Token counting (for cost estimation)
cost_per_token = 0.00001  # Example cost per token
encoder = tiktoken.get_encoding("cl100k_base")

# Currency conversion rates
currency_rates = {
    "USD": 1,
    "EUR": 0.91,
    "INR": 83.0,
    "GBP": 0.78,
    "JPY": 150.0
}

# HuggingFace API configuration
HF_API_TOKEN = os.getenv("HF_API_TOKEN")
HF_SUMMARY_API = "https://api-inference.huggingface.co/models/facebook/bart-large-cnn"

# MULTIMODAL APIs - Add audio transcription
HF_AUDIO_TRANSCRIPTION_API = "https://api-inference.huggingface.co/models/openai/whisper-large-v3"

# Multiple Q&A models for reinforcement learning - Each serves a different purpose
HF_QA_MODELS = [
    {
         "name": "mistral-7b-instruct",
         "model_id": "mistralai/Mistral-7B-Instruct-v0.3",
         "weight": 1.0,                 # keep RL behavior identical
         "performance_score": 0.5,      # initial score unchanged
         "specialty": "General Q&A with provided context (chat-completion)"
     },
     {
         "name": "distilbert-squad", 
         "url": "https://api-inference.huggingface.co/models/distilbert-base-cased-distilled-squad",
         "weight": 1.0,
         "performance_score": 0.5,
         "specialty": "Fast responses - Lighter model for quick answers"
     },
     {
         "name": "longformer-squad",
         "url": "https://api-inference.huggingface.co/models/allenai/longformer-large-4096-finetuned-triviaqa", 
         "weight": 1.0,
         "performance_score": 0.5,
         "specialty": "Long documents - Handles large context better"
     }
 ]

if not HF_API_TOKEN:
    st.sidebar.error("⚠️ HuggingFace API token not found. Please add it to .env file")

# --- Reinforcement Learning System ---
class ReinforcementLearningSystem:
    def __init__(self, feedback_file="model_feedback.json"):
        self.feedback_file = feedback_file
        self.model_performance = defaultdict(lambda: {"likes": 0, "dislikes": 0, "total": 0})
        self.recent_feedback = deque(maxlen=100)  # Keep last 100 feedback entries
        self.load_feedback_data()
    
    def load_feedback_data(self):
        """Load existing feedback data"""
        try:
            if os.path.exists(self.feedback_file):
                with open(self.feedback_file, 'r') as f:
                    data = json.load(f)
                    self.model_performance = defaultdict(lambda: {"likes": 0, "dislikes": 0, "total": 0})
                    for model, stats in data.get("performance", {}).items():
                        self.model_performance[model] = stats
                    self.recent_feedback = deque(data.get("recent_feedback", []), maxlen=100)
        except Exception as e:
            print(f"Error loading feedback data: {e}")
    
    def save_feedback_data(self):
        """Save feedback data to file"""
        try:
            data = {
                "performance": dict(self.model_performance),
                "recent_feedback": list(self.recent_feedback),
                "last_updated": datetime.now().isoformat()
            }
            with open(self.feedback_file, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Error saving feedback data: {e}")
    
    def record_feedback(self, model_name, question, answer, feedback, context_quality=None):
        """Record user feedback for a model's response"""
        feedback_entry = {
            "model": model_name,
            "question": question[:100],  # Truncate for storage
            "answer": answer[:200],      # Truncate for storage
            "feedback": feedback,        # "like" or "dislike"
            "timestamp": datetime.now().isoformat(),
            "context_quality": context_quality
        }
        
        # Update performance stats
        self.model_performance[model_name]["total"] += 1
        if feedback == "like":
            self.model_performance[model_name]["likes"] += 1
        else:
            self.model_performance[model_name]["dislikes"] += 1
        
        # Store recent feedback
        self.recent_feedback.append(feedback_entry)
        
        # Save to file
        self.save_feedback_data()
        
        # Update model weights
        self.update_model_weights()
    
    def update_model_weights(self):
        """Update model weights based on performance"""
        for model in HF_QA_MODELS:
            model_name = model["name"]
            stats = self.model_performance[model_name]
            
            if stats["total"] > 0:
                # Calculate performance score (likes / total)
                performance = stats["likes"] / stats["total"]
                model["performance_score"] = performance
                
                # Adjust weights - better performing models get higher weights
                if performance > 0.7:
                    model["weight"] = 1.5  # High performance
                elif performance > 0.5:
                    model["weight"] = 1.0  # Average performance
                else:
                    model["weight"] = 0.7  # Low performance
    
    def get_model_stats(self):
        """Get performance statistics for all models"""
        stats = {}
        for model_name, data in self.model_performance.items():
            if data["total"] > 0:
                stats[model_name] = {
                    "likes": data["likes"],
                    "dislikes": data["dislikes"],
                    "total": data["total"],
                    "like_rate": data["likes"] / data["total"],
                    "performance_score": data["likes"] / data["total"]
                }
        return stats
    
    def get_best_model(self):
        """Get the currently best performing model"""
        best_model = None
        best_score = 0
        
        for model in HF_QA_MODELS:
            if model["performance_score"] > best_score:
                best_score = model["performance_score"]
                best_model = model
        
        return best_model or HF_QA_MODELS[0]

# Initialize RL system
rl_system = ReinforcementLearningSystem()

# --- Fallback vector store for when FAISS is not available ---
class SimpleTextStore:
    """Simple fallback when FAISS is not available"""
    def __init__(self, chunks):
        self.chunks = chunks
        
    def similarity_search(self, query, k=3):
        """Simple text similarity based on keyword matching"""
        query_words = set(query.lower().split())
        
        chunk_scores = []
        for i, chunk in enumerate(self.chunks):
            chunk_words = set(chunk.lower().split())
            overlap = len(query_words.intersection(chunk_words))
            partial_matches = sum(1 for qword in query_words 
                                for cword in chunk_words 
                                if qword in cword or cword in qword)
            
            total_score = overlap * 2 + partial_matches
            
            if total_score > 0:
                chunk_scores.append((chunk, total_score))
        
        chunk_scores.sort(key=lambda x: x[1], reverse=True)
        
        class SimpleDoc:
            def __init__(self, content):
                self.page_content = content
        
        return [SimpleDoc(chunk[0]) for chunk in chunk_scores[:k]]

# --- Enhanced Q&A Functions ---
@st.cache_data(show_spinner=False)
def translate_text(text, dest_lang):
    try:
        return GoogleTranslator(source='auto', target=dest_lang).translate(text)
    except Exception as e:
        return f"❌ Translation error: {e}"

@st.cache_data(show_spinner=False)
def summarize_with_hf(text):
    if not text.strip():
        return "❌ No text to summarize"
        
    if not HF_API_TOKEN:
        st.error("Please add your HuggingFace API token to .env file")
        return None
        
    headers = {"Authorization": f"Bearer {HF_API_TOKEN}"}
    try:
        clean_text = ' '.join(text.split())[:4000]
        
        payload = {
            "inputs": clean_text,
            "parameters": {
                "max_length": 300,  # Increased from 150 to 300 for longer summaries
                "min_length": 80,   # Increased from 30 to 80 for more content
                "do_sample": False
            }
        }
        
        response = requests.post(
            HF_SUMMARY_API,
            headers=headers,
            json=payload,
            timeout=30
        )
        
        if response.status_code == 503:
            return "⚠️ Model is loading, please try again in 30 seconds"
        elif response.status_code == 401:
            st.error("Invalid API token")
            return None
        elif not response.ok:
            return f"❌ API Error: {response.status_code}"
            
        result = response.json()
        if isinstance(result, list):
            return result[0].get("summary_text", "No summary returned")
        return result.get("summary_text", "No summary returned")

    except requests.exceptions.RequestException as e:
        return f"❌ Network error: {str(e)}"
    except Exception as e:
        return f"❌ Unexpected error: {str(e)}"

def answer_question_with_rl(question, context):
    """Enhanced Q&A with reinforcement learning model selection"""
    if not HF_API_TOKEN:
        return "❌ HuggingFace API token required", "no_model"
    
    # Sort models by weight (best performing first)
    sorted_models = sorted(HF_QA_MODELS, key=lambda x: x["weight"], reverse=True)
    
    headers = {"Authorization": f"Bearer {HF_API_TOKEN}"}
    
    for model in sorted_models:
        try:
             # Branch 1: Chat-completion models (e.g., Mistral-7B Instruct)
             if "model_id" in model:
                 client = InferenceClient(api_key=HF_API_TOKEN)  # providerless HF Inference API
                 messages = [
                     {
                         "role": "system",
                         "content": (
                             "You are a careful assistant. Answer ONLY using the provided context. "
                             "If the answer is not in the context, say you don't know."
                         ),
                     },
                     {
                         "role": "user",
                         "content": (
                             f"Context:\n{context}\n\n"
                             f"Question: {question}\n"
                             "Answer concisely:"
                         ),
                     },
                 ]
                 out = client.chat.completions.create(
                     model=model["model_id"],
                     messages=messages,
                     max_tokens=256,
                     temperature=0.2,
                     top_p=0.9,
                 )
                 content = out.choices[0].message.content.strip() if out and out.choices else ""
                 answer_text = content or "❌ Empty response from model"
                 enhanced_answer = f"{answer_text}\n\n🤖 *Model: {model['name']} | Confidence: n/a*"
                 return enhanced_answer, model["name"]
 
             # Branch 2: Legacy extractive QA endpoints (unchanged)
             if "url" in model:
                 payload = {"inputs": {"question": question, "context": context}}
                 response = requests.post(model["url"], headers=headers, json=payload, timeout=60)
                 if response.status_code == 200:
                     data = response.json()
                     if isinstance(data, dict) and 'answer' in data:
                         confidence = data.get('score', 0.5)
                         answer = data['answer']
                         enhanced_answer = f"{answer}\n\n🤖 *Model: {model['name']} | Confidence: {confidence:.2f}*"
                         return enhanced_answer, model["name"]
         
        except Exception as e:
             print(f"Model {model['name']} failed: {e}")
             continue
     
             return "❌ All models failed to respond", "no_model"
def count_tokens(text):
    return len(encoder.encode(text))

def extract_pdf_text(uploaded_file):
    """Fixed PDF text extraction function"""
    try:
        with pdfplumber.open(uploaded_file) as pdf:
            text_chunks = []
            total_pages = len(pdf.pages)
            
            for i, page in enumerate(pdf.pages):
                page_text = page.extract_text() or ''
                if page_text:
                    text_chunks.append(page_text)
                
                # Yield progress
                progress = (i + 1) / total_pages
                yield progress, i + 1, total_pages
            
            # Final yield with text and word count
            full_text = "\n".join(text_chunks)
            if full_text.strip():
                word_count = len(full_text.split())
                yield full_text, word_count
            else:
                yield "⚠️ No readable text found in PDF", 0
                
    except Exception as e:
        st.error(f"PDF extraction failed: {str(e)}")
        yield "❌ PDF processing error", 0

def text_to_speech_gtts(text, lang="en"):
    """Generate speech audio using gTTS."""
    try:
        # Clean text for TTS
        clean_text = text.replace("🤖", "").replace("*", "").strip()
        if not clean_text:
            return None
            
        tts = gTTS(text=clean_text, lang=lang)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
            tts.save(fp.name)
            return fp.name
    except Exception as e:
        st.error(f"Error generating speech: {str(e)}")
        return None

# --- Vector Store Functions ---
@st.cache_resource(show_spinner=False)
def get_embedding_model():
    """Load embedding model once and cache it"""
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

def save_document_to_db(user_id, doc_type, embeddings, text, title):
    """Save document to database"""
    doc_id = str(uuid.uuid4())
    session = Session()
    
    # Serialize data
    embeddings_bytes = pickle.dumps(embeddings)
    text_bytes = text.encode('utf-8')
    
    new_doc = Document(
        id=doc_id,
        user_id=user_id,
        document_type=doc_type,
        content=embeddings_bytes,
        text_content=text_bytes,
        title=title
    )
    session.add(new_doc)
    session.commit()
    return doc_id

def load_document_from_db(doc_id):
    """Load document from database"""
    session = Session()
    doc = session.query(Document).filter_by(id=doc_id).first()
    if not doc:
        return None, None, None
    
    # Deserialize data
    embeddings = pickle.loads(doc.content)
    text = doc.text_content.decode('utf-8')
    return embeddings, text, doc.title

@st.cache_data(show_spinner="Processing document...")
def process_large_document(text, _embedding_model, doc_type="text", title="Document"):
    """Chunk text and create vector store"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    
    chunks = text_splitter.split_text(text)
    
    if FAISS_AVAILABLE:
        try:
            vector_store = FAISS.from_texts(chunks, _embedding_model)
            
            # Save to database if user is authenticated
            if 'user' in st.session_state and st.session_state.user:
                user_id = st.session_state.user["id"]
                doc_id = save_document_to_db(
                    user_id, 
                    doc_type, 
                    vector_store, 
                    text,
                    title
                )
                st.session_state.current_doc_id = doc_id
                
            return vector_store
        except Exception as e:
            st.warning(f"⚠️ FAISS initialization failed: {e}. Using simple text search as fallback.")
            return SimpleTextStore(chunks)
    else:
        return SimpleTextStore(chunks)

def answer_with_context(question, vector_store, _embedding_model, k=3):
    """Retrieve relevant chunks and generate answer with RL"""
    docs = vector_store.similarity_search(question, k=k)
    context = "\n\n".join([doc.page_content for doc in docs])
    
    # Use RL-enhanced answer function
    answer, model_used = answer_question_with_rl(question, context)
    return answer, model_used

# --- MULTIMODAL Processing Functions ---

def transcribe_audio_with_hf(audio_bytes):
    """Transcribe audio using HuggingFace Whisper API with better error handling"""
    if not HF_API_TOKEN:
        return "❌ HuggingFace API token required for audio transcription"
    
    headers = {"Authorization": f"Bearer {HF_API_TOKEN}"}
    
    try:
        # Ensure audio_bytes is not empty
        if not audio_bytes or len(audio_bytes) < 1000:  # Minimum audio size check
            return "❌ Audio file too small or empty"
        
        # Send audio bytes directly to the API
        response = requests.post(
            HF_AUDIO_TRANSCRIPTION_API,
            headers=headers,
            data=audio_bytes,
            timeout=120
        )
        
        if response.status_code == 503:
            return "⚠️ Audio model is loading, please try again in 30 seconds"
        elif response.status_code == 401:
            return "❌ Invalid API token for audio transcription"
        elif response.status_code == 400:
            return "❌ Invalid audio format. Please try a different audio file."
        elif not response.ok:
            return f"❌ Audio API Error: {response.status_code} - {response.text}"
        
        result = response.json()
        
        # Handle different response formats
        if isinstance(result, dict):
            if 'text' in result:
                transcribed_text = result['text'].strip()
                return transcribed_text if transcribed_text else "❌ No speech detected in audio"
            elif 'error' in result:
                return f"❌ API Error: {result['error']}"
        elif isinstance(result, list) and len(result) > 0:
            transcribed_text = result[0].get('text', '').strip()
            return transcribed_text if transcribed_text else "❌ No speech detected in audio"
        
        return "❌ Could not transcribe audio - unexpected response format"
        
    except requests.exceptions.Timeout:
        return "⚠️ Transcription timed out. Please try with a shorter audio clip."
    except requests.exceptions.RequestException as e:
        return f"❌ Network error during transcription: {str(e)}"
    except Exception as e:
        return f"❌ Transcription error: {str(e)}"

def transcribe_audio_local(audio_file):
    """Enhanced local transcription with better audio preprocessing"""
    try:
        recognizer = sr.Recognizer()
        
        # Optimize recognizer settings
        recognizer.energy_threshold = 300
        recognizer.dynamic_energy_threshold = True
        recognizer.pause_threshold = 0.8
        recognizer.phrase_threshold = 0.3
        
        # Convert and optimize audio file
        audio = AudioSegment.from_file(audio_file)
        
        # Normalize audio (improve recognition accuracy)
        audio = audio.normalize()
        
        # Convert to mono if stereo
        if audio.channels > 1:
            audio = audio.set_channels(1)
        
        # Set sample rate to 16kHz (optimal for speech recognition)
        audio = audio.set_frame_rate(16000)
        
        # Use a more robust temporary file approach
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as wav_file:
            wav_file_path = wav_file.name
        
        # Export optimized audio
        audio.export(wav_file_path, format="wav")
        
        # Transcribe using speech_recognition
        with sr.AudioFile(wav_file_path) as source:
            # Adjust for ambient noise
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio_data = recognizer.record(source)
            
            # Try multiple recognition engines
            try:
                text = recognizer.recognize_google(audio_data, language='en-US')
                if text.strip():
                    return text.strip()
            except sr.UnknownValueError:
                # Try with different language setting
                try:
                    text = recognizer.recognize_google(audio_data)
                    if text.strip():
                        return text.strip()
                except:
                    pass
        
        # Cleanup - try multiple times if file is locked
        max_attempts = 3
        for attempt in range(max_attempts):
            try:
                os.unlink(wav_file_path)
                break
            except PermissionError:
                if attempt < max_attempts - 1:
                    time.sleep(0.1)
                else:
                    pass
        
        return "❌ Could not understand the audio. Please speak clearly and try again."
        
    except sr.UnknownValueError:
        return "❌ Could not understand the audio. Please speak more clearly."
    except sr.RequestError as e:
        return f"❌ Speech recognition service error: {e}"
    except Exception as e:
        return f"❌ Local transcription error: {e}"

def process_audio_file(uploaded_audio):
    """Process uploaded audio file"""
    try:
        # Save to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_audio.name.split('.')[-1]}") as tmp:
            tmp.write(uploaded_audio.read())
            tmp_path = tmp.name
        
        # Read back as bytes
        with open(tmp_path, 'rb') as f:
            audio_bytes = f.read()
        
        # Process with HF API
        transcription = transcribe_audio_with_hf(audio_bytes)
        
        # If HF fails, try local
        if transcription.startswith("❌") or transcription.startswith("⚠️"):
            transcription = transcribe_audio_local(tmp_path)
        
        # Clean up
        try:
            os.unlink(tmp_path)
        except:
            pass
        
        return transcription
        
    except Exception as e:
        return f"❌ Audio processing error: {str(e)}"

def process_recorded_audio(audio_bytes):
    """Enhanced live recorded audio processing"""
    if not audio_bytes:
        return "❌ No audio recorded"
    
    # Check audio size
    if len(audio_bytes) < 1000:
        return "❌ Recording too short. Please record for at least 1 second."
    
    try:
        # Try HuggingFace API first
        with st.spinner("🎤 Processing your recording with AI..."):
            transcription = transcribe_audio_with_hf(audio_bytes)
        
        # If HF fails, save to temp file and try local
        if transcription.startswith("❌") or transcription.startswith("⚠️"):
            st.warning("Trying alternative transcription method...")
            
            # Create temporary file with better handling
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
                temp_file.write(audio_bytes)
                temp_file_path = temp_file.name
            
            # Process the recording with local method
            with st.spinner("🎤 Using local speech recognition..."):
                transcription = transcribe_audio_local(temp_file_path)
            
            # Clean up
            try:
                os.unlink(temp_file_path)
            except PermissionError:
                pass
        
        return transcription
        
    except Exception as e:
        return f"❌ Recording processing error: {str(e)}"

# --- Authentication Functions ---
def create_user(username, password, email):
    session = Session()
    if session.query(User).filter_by(username=username).first():
        return False, "Username already exists"
    
    hashed = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())
    new_user = User(username=username, password_hash=hashed, email=email)
    session.add(new_user)
    session.commit()
    return True, "User created successfully"

def verify_user(username, password):
    session = Session()
    user = session.query(User).filter_by(username=username).first()
    if not user:
        return False, None
    if bcrypt.checkpw(password.encode('utf-8'), user.password_hash):
        return True, user
    return False, None

def get_user_documents(user_id):
    session = Session()
    return session.query(Document).filter_by(user_id=user_id).order_by(desc(Document.created_at)).all()

# --- Modern CSS Styling ---
st.markdown("""
<style>
/* CSS Variables for Theming */
:root {
    --primary: #3498db;
    --primary-dark: #2980b9;
    --secondary: #8e44ad;
    --success: #2ecc71;
    --warning: #f1c40f;
    --danger: #e74c3c;
    --background: #ffffff;
    --text: #2c3e50;
    --text-light: #7f8c8d;
    --card-bg: #ffffff;
    --card-shadow: 0 8px 20px rgba(0,0,0,0.08);
    --border: rgba(0,0,0,0.1);
    --gradient-primary: linear-gradient(45deg, #3498db, #2980b9);
    --gradient-secondary: linear-gradient(45deg, #8e44ad, #9b59b6);
}

/* Dark Mode */
@media (prefers-color-scheme: dark) {
    :root {
        --primary: #4aa3df;
        --primary-dark: #357abd;
        --background: #1a1a1a;
        --text: #ecf0f1;
        --text-light: #bdc3c7;
        --card-bg: #2c3e50;
        --card-shadow: 0 8px 20px rgba(0,0,0,0.2);
        --border: rgba(255,255,255,0.1);
    }
}

/* Core Styles */
.main {
    background: var(--background);
    color: var(--text);
}

.entry-container {
    background: var(--card-bg);
    box-shadow: var(--card-shadow);
    border-radius: 25px;
    padding: 3rem 2rem;
    margin: 2rem auto;
    max-width: 800px;
    text-align: center;
}

.entry-title {
    background: var(--gradient-primary);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 3rem;
    font-weight: 800;
    margin-bottom: 1.5rem;
}

/* Buttons */
.stButton > button {
    background: var(--gradient-primary);
    color: white;
    border: none;
    padding: 0.8rem 1.5rem;
    border-radius: 50px;
    font-weight: 600;
    transition: all 0.3s ease;
    width: 100%;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 5px 15px rgba(52, 152, 219, 0.4);
}

/* Guest Mode Banner Styling */
.guest-mode-warning {
    background: linear-gradient(135deg, #ff6b6b 0%, #feca57 100%);
    color: white;
    padding: 1rem 1.5rem;
    border-radius: 12px;
    box-shadow: 0 4px 15px rgba(255, 107, 107, 0.2);
    font-weight: 500;
    animation: pulse 2s infinite;
    border: 2px solid rgba(255, 255, 255, 0.2);
}

.guest-mode-button {
    background: white !important;
    color: #ff6b6b !important;
    border: none !important;
    padding: 0.8rem 1.5rem !important;
    border-radius: 50px !important;
    font-weight: 600 !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1) !important;
}

.guest-mode-button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.15) !important;
    background: #fafafa !important;
}

@keyframes pulse {
    0% {
        box-shadow: 0 4px 15px rgba(255, 107, 107, 0.2);
    }
    50% {
        box-shadow: 0 4px 20px rgba(255, 107, 107, 0.4);
    }
    100% {
        box-shadow: 0 4px 15px rgba(255, 107, 107, 0.2);
    }
}

/* Guest Box */
.guest-box {
    background: linear-gradient(45deg, 
        rgba(52, 152, 219, 0.1), 
        rgba(142, 68, 173, 0.1)
    );
    border-radius: 20px;
    padding: 2rem;
    margin: 2rem 0;
    border: 2px dashed var(--primary);
}

.guest-title {
    color: var(--primary);
    font-size: 1.4rem;
    font-weight: 600;
    margin-bottom: 1rem;
}

/* Form Fields */
.stTextInput > div > div > input,
.stTextArea textarea {
    background: var(--background);
    color: var(--text);
    border: 2px solid var(--border);
    border-radius: 10px;
    padding: 0.8rem 1rem;
}

.stTextInput > div > div > input:focus,
.stTextArea textarea:focus {
    border-color: var(--primary);
    box-shadow: 0 0 0 2px rgba(52, 152, 219, 0.2);
}

/* Chat Messages */
.chat-message {
    background: var(--card-bg);
    border-radius: 15px;
    padding: 1.2rem;
    margin: 1rem 0;
    border-left: 4px solid var(--primary);
}

/* Responsive Design */
@media (max-width: 768px) {
    .entry-title {
        font-size: 2rem;
    }
    
    .feature-card {
        margin: 0.5rem 0;
    }
}

/* Accessibility */
* {
    outline-color: var(--primary);
}

.stButton > button:focus {
    box-shadow: 0 0 0 3px rgba(52, 152, 219, 0.4);
}

</style>
""", unsafe_allow_html=True)

def show_welcome_page():
    """Modern welcome page with enhanced styling"""
    st.markdown("""
        <div class="entry-container">
            <div style="display: flex; align-items: center; justify-content: center; margin-bottom: 1.5rem;">
                <img src="data:image/png;base64,{}" width="64px" style="margin-right: 1rem;"/>
                <h1 class="entry-title" style="margin: 0;">Smart Document Assistant</h1>
            </div>
            <p>AI-powered document processing with voice, text, and PDF support</p>
        </div>
    """.format(
        base64.b64encode(open("logo.png", "rb").read()).decode()
    ) if os.path.exists("logo.png") else """
        <div class="entry-container">
            <h1 class="entry-title">🌀 Smart Document Assistant</h1>
            <p>AI-powered document processing with voice, text, and PDF support</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Streamlit native buttons
    if st.button("🔐 Login", use_container_width=True):
        st.session_state.auth_page = "login"
        st.rerun()
    
    if st.button("📝 Create Account", use_container_width=True):
        st.session_state.auth_page = "register"
        st.rerun()
    
   
    
    if st.button("👤 Continue as Guest", use_container_width=True):
        st.session_state.guest_mode = True
        st.session_state.authenticated = True
        st.session_state.user = {
            "id": "guest",
            "username": "Guest User",
            "email": "guest@example.com"
        }
        st.success("Welcome, Guest!")
        st.rerun()

def show_login_page():
    """Modern login page"""
    logo_html = """
        <div class="auth-card">
            <div class="auth-logo">
                <img src="data:image/png;base64,{}" width="64px" style="margin-bottom: 1rem;"/>
            </div>
            <h1>Welcome Back!</h1>
            <p>Login to access your saved documents and personalized AI assistant</p>
        </div>
    """.format(base64.b64encode(open("logo.png", "rb").read()).decode()) if os.path.exists("logo.png") else """
        <div class="auth-card">
            <div class="auth-logo">🔐</div>
            <h1>Welcome Back!</h1>
            <p>Login to access your saved documents and personalized AI assistant</p>
        </div>
    """
    
    st.markdown(logo_html, unsafe_allow_html=True)
    
    with st.form("login_form", clear_on_submit=False):
        username = st.text_input("👤 Username", placeholder="Enter your username", key="login_username")
        password = st.text_input("🔒 Password", type="password", placeholder="Enter your password", key="login_password")
        
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            login_submit = st.form_submit_button("🚀 Login", use_container_width=True)
        with col_btn2:
            if st.form_submit_button("🏠 Back to Home", use_container_width=True):
                st.session_state.auth_page = "welcome"
                st.rerun()
        
        if login_submit:
            if not username or not password:
                st.error("⚠️ Please enter both username and password")
            else:
                with st.spinner("🔐 Logging in..."):
                    success, user = verify_user(username, password)
                    if success:
                        st.session_state.user = {
                            "id": user.id,
                            "username": user.username,
                            "email": user.email
                        }
                        st.session_state.authenticated = True
                        st.session_state.guest_mode = False
                        st.success(f"✅ Welcome back, {user.username}!")
                        time.sleep(1)
                        st.rerun()
                    else:
                        st.error("❌ Invalid username or password")
    
    
    # Handle button clicks
    if st.button("📝 Create New Account", key="login_create", use_container_width=True):
        st.session_state.auth_page = "register"
        st.rerun()
        
    if st.button("👤 Try as Guest Instead", key="login_guest", use_container_width=True):
        st.session_state.guest_mode = True
        st.session_state.authenticated = True
        st.session_state.user = {
            "id": "guest",
            "username": "Guest User",
            "email": "guest@example.com"
        }
        st.success("Welcome, Guest!")
        time.sleep(1)
        st.rerun()

def show_register_page():
    """Modern registration page"""
    logo_html = """
        <div class="auth-card">
            <div class="auth-logo">
                <img src="data:image/png;base64,{}" width="64px" style="margin-bottom: 1rem;"/>
            </div>
            <h1>Join Us Today!</h1>
            <p>Create your account to save documents and get personalized AI assistance</p>
        </div>
    """.format(base64.b64encode(open("logo.png", "rb").read()).decode()) if os.path.exists("logo.png") else """
        <div class="auth-card">
            <div class="auth-logo">📝</div>
            <h1>Join Us Today!</h1>
            <p>Create your account to save documents and get personalized AI assistance</p>
        </div>
    """
    
    st.markdown(logo_html, unsafe_allow_html=True)
    
    with st.form("register_form", clear_on_submit=False):
        new_username = st.text_input("👤 Choose Username", placeholder="Enter a unique username", key="reg_username")
        new_email = st.text_input("📧 Email Address", placeholder="Enter your email", key="reg_email")
        new_password = st.text_input("🔒 Password", type="password", placeholder="Create a strong password", key="reg_password")
        confirm_password = st.text_input("🔒 Confirm Password", type="password", placeholder="Confirm your password", key="reg_confirm")
        
        # Password strength indicator
        if new_password:
            strength = 0
            if len(new_password) >= 8:
                strength += 1
            if any(c.isupper() for c in new_password):
                strength += 1
            if any(c.islower() for c in new_password):
                strength += 1
            if any(c.isdigit() for c in new_password):
                strength += 1
            
            strength_text = ["Very Weak", "Weak", "Fair", "Good", "Strong"][strength]
            strength_color = ["#e74c3c", "#e67e22", "#f1c40f", "#2ecc71", "#27ae60"][strength]
            st.markdown(f"Password Strength: <span style='color: {strength_color}; font-weight: 600;'>{strength_text}</span>", unsafe_allow_html=True)
        
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            reg_submit = st.form_submit_button("🎉 Create Account", use_container_width=True)
        with col_btn2:
            if st.form_submit_button("🏠 Back to Home", use_container_width=True):
                st.session_state.auth_page = "welcome"
                st.rerun()
        
        if reg_submit:
            # Validation
            if not all([new_username, new_email, new_password, confirm_password]):
                st.error("⚠️ Please fill in all fields")
            elif new_password != confirm_password:
                st.error("❌ Passwords do not match")
            elif len(new_password) < 6:
                st.error("❌ Password must be at least 6 characters long")
            elif "@" not in new_email:
                st.error("❌ Please enter a valid email address")
            else:
                with st.spinner("📝 Creating your account..."):
                    success, message = create_user(new_username, new_password, new_email)
                    if success:
                        st.success("🎉 Account created successfully!")
                        st.balloons()
                        st.info("👉 Please login with your new credentials")
                        time.sleep(2)
                        st.session_state.auth_page = "login"
                        st.rerun()
                    else:
                        st.error(f"❌ {message}")
    
    
    # Handle button clicks
    if st.button("🔐 Login Instead", key="reg_login", use_container_width=True):
        st.session_state.auth_page = "login"
        st.rerun()
        
    if st.button("👤 Try as Guest", key="reg_guest", use_container_width=True):
        st.session_state.guest_mode = True
        st.session_state.authenticated = True
        st.session_state.user = {
            "id": "guest",
            "username": "Guest User",
            "email": "guest@example.com"
        }
        st.success("Welcome, Guest!")
        time.sleep(1)
        st.rerun()

def show_auth_router():
    """Route to appropriate auth page"""
    if st.session_state.auth_page == "welcome":
        show_welcome_page()
    elif st.session_state.auth_page == "login":
        show_login_page()
    elif st.session_state.auth_page == "register":
        show_register_page()

# --- Main App UI ---
def main_app():
    # Guest mode banner with improved styling
    if st.session_state.guest_mode:
        st.markdown("""
            <div class="guest-mode-warning">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        👤 <strong>Guest Mode Active</strong> - You're using all features, but documents won't be saved.
                    </div>
                    
                
            </div>
        """, unsafe_allow_html=True)
        
        # Hidden button that will be triggered by the HTML button
        with st.container():
            st.markdown('<div style="display: none;">', unsafe_allow_html=True)
            if st.button("📝 Create Account", 
                        key="guest_create_account",
                        type="primary",
                        use_container_width=True,
                        help="Create an account to save your documents"):
                st.session_state.auth_page = "register"
                st.session_state.authenticated = False
                st.session_state.guest_mode = False
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

    # Logo and title on the same line with better spacing
    st.markdown("""
        <div style="display: flex; align-items: center; gap: 10px;">
            <img src="data:image/png;base64,{}" width="32px" />
            <h1 style="margin: 0;">Smart Multimodal Document Assistant</h1>
        </div>
    """.format(
        base64.b64encode(open("logo.png", "rb").read()).decode()
    ) if os.path.exists("logo.png") else """
        <h1 style="margin: 0;">🌀 Smart Multimodal Document Assistant</h1>
    """, unsafe_allow_html=True)


    st.markdown("<div style='text-align: center; margin-bottom: 2rem; color: #7f8c8c;'>📝 Text • 📄 PDF • 🎤 Audio • 🎙️ Live Recording - Powered by AI Learning</div>", unsafe_allow_html=True)

    # Show AI Performance Dashboard in sidebar
    with st.sidebar:
        user_display = st.session_state.user['username']
        if st.session_state.guest_mode:
            st.markdown(f"### 👤 {user_display} (Guest)")
            st.info("💾 Create an account to save documents!")
        else:
            st.markdown(f"### 👤 Welcome, {user_display}")
        
        st.markdown("### 🤖 AI Performance Dashboard")
        
        model_stats = rl_system.get_model_stats()
        if model_stats:
            for model_name, stats in model_stats.items():
                with st.expander(f"📊 {model_name}"):
                    st.metric("Total Responses", stats["total"])
                    st.metric("Like Rate", f"{stats['like_rate']:.1%}")
                    
                    # Performance bar
                    st.markdown(f"""
                    <div class="performance-bar">
                        <div class="performance-fill" style="width: {stats['like_rate']*100}%"></div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.write(f"👍 {stats['likes']} | 👎 {stats['dislikes']}")
        else:
            st.info("🌱 Start asking questions to see AI performance!")
        
        # Show best performing model
        best_model = rl_system.get_best_model()
        st.success(f"🏆 Best Model: {best_model['name']}")
        
        # Document management (only for registered users)
        if not st.session_state.guest_mode:
            st.markdown("---")
            st.markdown("### 📚 Document Management")
            
            if st.button("🔄 Refresh Document List", key="doc_refresh"):
                st.session_state.doc_list_refresh = True
                
            # Load user's documents
            docs = get_user_documents(st.session_state.user["id"])
            
            if docs:
                doc_options = [f"{doc.title} ({doc.created_at.strftime('%Y-%m-%d')})" for doc in docs]
                selected_doc = st.selectbox("Your Documents", doc_options)
                
                if st.button("📂 Load Selected Document"):
                    doc_index = doc_options.index(selected_doc)
                    doc_id = docs[doc_index].id
                    embeddings, text, title = load_document_from_db(doc_id)
                    
                    if embeddings:
                        st.session_state.vector_store = embeddings
                        st.session_state.document_text = text
                        st.session_state.current_doc_id = doc_id
                        st.success(f"Document '{title}' loaded!")
                    else:
                        st.error("Failed to load document")
            else:
                st.info("No saved documents yet")
        else:
            st.markdown("---")
            st.markdown("### 📚 Document Management")
            st.info("💾 Sign up to save and manage documents!")
            
        # Export feedback data
        st.markdown("---")
        if st.button("📥 Export Learning Data"):
            feedback_data = {
                "model_performance": dict(rl_system.model_performance),
                "recent_feedback": list(rl_system.recent_feedback),
                "export_time": datetime.now().isoformat()
            }
            st.download_button(
                "Download AI Learning Data",
                json.dumps(feedback_data, indent=2),
                "ai_learning_data.json",
                "application/json"
            )
            
        # Account management
        st.markdown("---")
        if st.session_state.guest_mode:
            if st.button("📝 Create Account"):
                st.session_state.auth_page = "register"
                st.session_state.authenticated = False
                st.session_state.guest_mode = False
                st.rerun()
        
        # Logout button
        if st.button("🚪 Logout"):
            st.session_state.authenticated = False
            st.session_state.user = None
            st.session_state.guest_mode = False
            st.session_state.auth_page = "welcome"
            st.success("👋 Logged out successfully!")
            time.sleep(1)
            st.rerun()

    # ENHANCED Input options with multimodal support
    st.markdown("## 📂 Choose Your Input Method")
    input_options = ["Text", "PDF", "Audio File", "Live Recording"]
    input_option = st.radio("Input source:", input_options, horizontal=True, key="input_option")

    text = ""
    audio_text = ""

    if input_option == "Text":
        text = st.text_area("Enter text:", height=200, key="text_input")

    elif input_option == "PDF":
        uploaded_file = st.file_uploader("Upload PDF", type="pdf", 
                                         help="Large PDFs will be processed in chunks for efficient memory usage")
        if uploaded_file:
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            extracted_text = ""
            word_count = 0
            total_pages = 0
            
            extraction_generator = extract_pdf_text(uploaded_file)
            
            for result in extraction_generator:
                if len(result) == 3:
                    progress, current_page, total_pages = result
                    progress_bar.progress(progress)
                    status_text.text(f"📄 Processing page {current_page}/{total_pages}...")
                else:
                    extracted_text, word_count = result
                    break
            
            if extracted_text and not extracted_text.startswith(("❌", "⚠️")):
                progress_bar.progress(1.0)
                time.sleep(0.2)
                progress_bar.empty()
                status_text.empty()
                st.success(f"✅ Extracted {word_count} words from {total_pages} pages")
                text = extracted_text
                st.session_state.document_text = extracted_text
                
                if st.checkbox("Show document preview"):
                    preview = text[:3000] + "..." if len(text) > 3000 else text
                    st.text_area("Document Preview", preview, height=200)
            elif extracted_text:
                st.error(extracted_text)

    elif input_option == "Live Recording":
        st.markdown("### 🎙️ Record Audio Live")
        st.info("💡 **Tips for better transcription:**")
        st.write("• Speak clearly and at a normal pace")
        st.write("• Ensure you're in a quiet environment")
        st.write("• Record for at least 2-3 seconds")
        st.write("• Keep the microphone close but not too close")
        
        # Audio recorder component
        audio_bytes = audio_recorder(
            text="Click to record",
            recording_color="#e74c3c",
            neutral_color="#34495e",
            icon_name="microphone",
            icon_size="2x",
            key="live_recorder"
        )
        
        if audio_bytes:
            st.success(f"✅ Recording captured: {len(audio_bytes)} bytes")
            st.audio(audio_bytes, format="audio/wav")
            
            # Process recorded audio with enhanced feedback
            if st.button("🎤 Transcribe Recording", key="transcribe_recording"):
                audio_text = process_recorded_audio(audio_bytes)
                
                if not audio_text.startswith("❌") and not audio_text.startswith("⚠️"):
                    st.success("✅ Recording transcribed successfully!")
                    
                    # IMPORTANT: Store transcription in session state and text variable
                    st.session_state.transcribed_text = audio_text
                    st.session_state.document_text = audio_text
                    
                    # Show transcription with better formatting
                    st.subheader("📝 Transcription:")
                    st.text_area("Transcribed Text", audio_text, height=200, key="live_transcription")
                    
                    # Show detailed info
                    word_count = len(audio_text.split())
                    char_count = len(audio_text)
                    st.info(f"📊 Transcribed {word_count} words ({char_count} characters) from recording")
                    
                    # Quality indicator
                    if word_count > 10:
                        st.success("🎯 Good quality transcription!")
                    elif word_count > 3:
                        st.warning("⚠️ Short transcription - consider recording more content")
                    else:
                        st.error("❌ Very short transcription - please try recording again")
                        
                    # Automatically refresh the page to show the transcription in action buttons
                    st.rerun()
                else:
                    st.error(audio_text)
                    st.info("💡 **Troubleshooting:**")
                    st.write("• Check your microphone permissions")
                    st.write("• Ensure you have a stable internet connection")
                    st.write("• Try speaking louder and more clearly")
                    st.write("• Record in a quieter environment")

    # Set text variable from session state if transcription exists
    if 'transcribed_text' in st.session_state and st.session_state.transcribed_text:
        if input_option == "Live Recording":
            text = st.session_state.transcribed_text
        elif input_option == "Audio File" and 'audio_transcribed_text' in st.session_state:
            text = st.session_state.audio_transcribed_text

    elif input_option == "Audio File":
        st.markdown("### 🎵 Upload Audio File")
        st.info("Supported formats: MP3, WAV, M4A, OGG, FLAC")
        
        uploaded_audio = st.file_uploader(
            "Choose an audio file", 
            type=['mp3', 'wav', 'm4a', 'ogg', 'flac'],
            help="Upload your audio file for AI transcription"
        )
        
        if uploaded_audio is not None:
            # Display audio player
            st.audio(uploaded_audio, format=f'audio/{uploaded_audio.type.split("/")[-1]}')
            
            # Process audio
            if st.button("🎤 Transcribe Audio", key="transcribe_file"):
                audio_text = process_audio_file(uploaded_audio)
                
                if not audio_text.startswith("❌") and not audio_text.startswith("⚠️"):
                    st.success("✅ Audio transcribed successfully!")
                    
                    # IMPORTANT: Store transcription properly
                    st.session_state.audio_transcribed_text = audio_text
                    st.session_state.document_text = audio_text
                    
                    # Show transcription
                    st.subheader("📝 Transcription:")
                    st.text_area("Transcribed Text", audio_text, height=200, key="audio_transcription")
                    
                    # Show word count
                    word_count = len(audio_text.split())
                    st.info(f"📊 Transcribed {word_count} words from audio")
                    
                    # Automatically refresh to show transcription in action buttons
                    st.rerun()
                else:
                    st.error(audio_text)

    # Language & Currency selection
    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        try:
            languages_dict = GoogleTranslator().get_supported_languages(as_dict=True)
        except:
            languages_dict = {
                'english': 'en', 'spanish': 'es', 'french': 'fr', 'german': 'de',
                'afrikaans': 'af', 'arabic': 'ar', 'chinese': 'zh', 'hindi': 'hi'
            }

        selected_name = st.selectbox("🌐 Target language:", options=list(languages_dict.keys()), 
                                     format_func=lambda x: x.capitalize())
        dest_lang = languages_dict[selected_name]

    with col2:
        selected_currency = st.selectbox("💰 Currency for cost estimation:", 
                                         options=list(currency_rates.keys()))

    # Enhanced Action buttons with multimodal indicators
    st.markdown("### ⚡ Actions")
    col1, col2, col3 = st.columns(3)
    with col1:
        translate_btn = st.button("🌐 Translate", help="Translate content to selected language")
    with col2:
        summarize_btn = st.button("📝 Summarize", help="Generate AI summary")
    with col3:
        summarize_translate_btn = st.button("📝➡️🌐 Summarize & Translate", help="Summarize then translate")

    # Results section for translate/summarize
    if any([translate_btn, summarize_btn, summarize_translate_btn]):
        if not text.strip() and not st.session_state.document_text.strip():
            st.warning("Please provide some content first! Upload a file, enter text, or record audio.")
            st.stop()
        
        # Use document text if no direct input
        if not text.strip():
            text = st.session_state.document_text
        
        with st.spinner("🤖 AI Processing..."):
            token_count = count_tokens(text)
            estimated_cost = token_count * cost_per_token * currency_rates[selected_currency]
            
            # Show input type in the info
            input_type_emoji = {
                "Text": "📝",
                "PDF": "📄", 
                "Audio File": "🎵",
                "Live Recording": "🎙️"
            }
            
            st.info(f"{input_type_emoji.get(input_option, '📝')} Input: {input_option} | 📊 Tokens: {token_count} | 💰 Cost: {estimated_cost:.6f} {selected_currency}")
            
            if translate_btn:
                st.subheader(f"🌐 Translated to {selected_name.capitalize()}:")
                translated_text = translate_text(text, dest_lang)
                st.write(translated_text)
                if translated_text and not translated_text.startswith("❌"):
                    audio_file = text_to_speech_gtts(translated_text, lang=dest_lang)
                    if audio_file:
                        st.audio(audio_file, format="audio/mp3")
                        os.unlink(audio_file)
            
            if summarize_btn:
                st.subheader("📝 Summary:")
                summary = summarize_with_hf(text)
                st.write(summary)
                if summary and not summary.startswith("❌") and not summary.startswith("⚠️"):
                    audio_file = text_to_speech_gtts(summary, lang="en")
                    if audio_file:
                        st.audio(audio_file, format="audio/mp3")
                        os.unlink(audio_file)
            
            if summarize_translate_btn:
                summary = summarize_with_hf(text)
                if summary and not summary.startswith("❌"):
                    translated_summary = translate_text(summary, dest_lang)
                    if translated_summary and not translated_summary.startswith("❌"):
                        st.subheader(f"📝➡️🌐 Translated Summary ({selected_name.capitalize()}):")
                        st.write(translated_summary)
                        audio_file = text_to_speech_gtts(translated_summary, lang=dest_lang)
                        if audio_file:
                            st.audio(audio_file, format="audio/mp3")
                            os.unlink(audio_file)
                    else:
                        st.error(translated_summary)
                else:
                    st.error(summary)

    # Enhanced Chatbot section with multimodal context
    st.markdown("---")
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown("## 🤖 Smart Multimodal Q&A Assistant")
        if input_option in ["Audio File", "Live Recording"]:
            st.caption("*Ask questions about your transcribed audio content!*")
        else:
            st.caption("*This AI learns from your feedback and gets better over time!*")
    with col2:
        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.session_state.vector_store = None
            st.session_state.feedback_given = set()
            st.success("Chat history cleared!")

    # Use document text if available
    if not text and st.session_state.document_text:
        text = st.session_state.document_text
        
    if text:
        # Show content type indicator
        content_indicator = {
            "Text": "📝 Text Content",
            "PDF": "📄 PDF Document", 
            "Audio File": "🎵 Audio Transcription",
            "Live Recording": "🎙️ Live Recording Transcription"
        }
        st.info(f"💬 Chatting about: {content_indicator.get(input_option, 'Content')}")
        
        question = st.text_area(
            "Ask a question about your content:",
            height=100,
            placeholder="Ask me anything about your document, audio, or content... The AI will learn from your feedback!",
            key="chat_input"
        )
        
        col1, col2 = st.columns([1, 5])
        with col1:
            send_btn = st.button("🚀 Send")
        with col2:
            if st.session_state.history:
                chat_data = "\n".join([
                    f"User ({chat['time']}): {chat['user']}\nBot ({chat.get('model', 'unknown')}): {chat['bot']}\nFeedback: {chat.get('feedback', 'none')}"
                    for chat in st.session_state.history
                ])
                st.download_button(
                    "📥 Download Chat History",
                    chat_data,
                    "multimodal_qa_history.txt",
                    "text/plain"
                )

        if send_btn and question and question.strip():
            question_tokens = count_tokens(question)
            
            if st.session_state.vector_store is None or st.session_state.document_text != text:
                with st.spinner("🔍 Indexing your content for intelligent search..."):
                    embedding_model = get_embedding_model()
                    doc_title = f"{input_option} - {datetime.now().strftime('%Y-%m-%d %H:%M')}"
                    st.session_state.vector_store = process_large_document(
                        text, 
                        embedding_model,
                        input_option,
                        doc_title
                    )
                    st.session_state.document_text = text
            
            with st.spinner("🤔 AI is analyzing your multimodal content..."):
                embedding_model = get_embedding_model()
                answer, model_used = answer_with_context(
                    question,
                    st.session_state.vector_store,
                    embedding_model
                )
                
                context_tokens = 1000
                total_tokens = context_tokens + question_tokens
                estimated_cost = total_tokens * cost_per_token * currency_rates[selected_currency]
                
                chat_id = f"chat_{len(st.session_state.history)}_{int(time.time())}"
                
                # Store chat entry with input type info
                st.session_state.history.append({
                    'id': chat_id,
                    'user': question,
                    'bot': answer,
                    'model': model_used,
                    'input_type': input_option,
                    'time': datetime.now().strftime("%H:%M:%S"),
                    'tokens': total_tokens,
                    'cost': estimated_cost,
                    'currency': selected_currency,
                    'feedback': None
                })

        # Display enhanced chat history
        if st.session_state.history:
            st.markdown("### 💬 Multimodal Conversation History")
            total_cost = sum(chat.get('cost', 0) for chat in st.session_state.history)
            total_tokens = sum(chat.get('tokens', 0) for chat in st.session_state.history)
            st.info(f"📊 Total Tokens: {total_tokens} | 💰 Total Cost: {total_cost:.6f} {selected_currency}")
            
            for chat in reversed(st.session_state.history):
                input_emoji = {
                    "Text": "📝",
                    "PDF": "📄", 
                    "Audio File": "🎵",
                    "Live Recording": "🎙️"
                }.get(chat.get('input_type', 'Text'), '📝')
                
                with st.expander(f"{input_emoji} Q: {chat['user'][:50]}... | ⏰ {chat['time']} | 🤖 {chat.get('model', 'unknown')}"):
                    st.markdown(f"**User:** {chat['user']}")
                    st.markdown(f"**Assistant:** {chat['bot']}")
                    st.caption(f"Source: {chat.get('input_type', 'Text')} | Model: {chat.get('model', 'unknown')} | Tokens: {chat['tokens']} | Cost: {chat['cost']:.6f} {chat['currency']}")
                    
                    # Feedback buttons
                    st.markdown("**Rate this response:**")
                    render_feedback_buttons(
                        chat['id'], 
                        chat['user'], 
                        chat['bot'], 
                        chat.get('model', 'unknown')
                    )
                    
                    # Audio playback
                    if st.button("🔊 Read Answer", key=f"read_{chat['id']}"):
                        clean_answer = chat['bot'].split('\n\n🤖')[0]
                        audio_file = text_to_speech_gtts(clean_answer, lang="en")
                        if audio_file:
                            st.audio(audio_file, format="audio/mp3")
                            os.unlink(audio_file)
    else:
        st.info("📂 Choose an input method above: Text, PDF, Audio File, or Live Recording to enable Q&A features")

# --- Entry Point ---
def render_feedback_buttons(chat_id, question, answer, model_name):
    """Render like/dislike buttons and record feedback for RL"""
    feedback_key = f"{chat_id}_{model_name}"
    col1, col2 = st.columns(2)
    
    # Check if there's a feedback message to show from previous interaction
    if f"feedback_{feedback_key}" in st.session_state:
        feedback_type, feedback_msg = st.session_state[f"feedback_{feedback_key}"]
        if feedback_type == "like":
            st.success(feedback_msg)
        else:
            st.warning(feedback_msg)
        # Clear the feedback message after showing it
        del st.session_state[f"feedback_{feedback_key}"]
    
    with col1:
        if st.button("👍 Like", key=f"like_{feedback_key}"):
            rl_system.record_feedback(model_name, question, answer, "like")
            # Store feedback message before rerun
            st.session_state[f"feedback_{feedback_key}"] = (
                "like",
                "👍 You liked this answer. Your feedback helps improve the assistant!"
            )
            st.rerun()
    with col2:
        if st.button("👎 Dislike", key=f"dislike_{feedback_key}"):
            rl_system.record_feedback(model_name, question, answer, "dislike")
            # Store feedback message before rerun
            st.session_state[f"feedback_{feedback_key}"] = (
                "dislike", 
                "👎 You disliked this answer. We'll use your feedback to get better."
            )
            st.rerun()
def main():
    # Show auth UI if not authenticated
    if not st.session_state.authenticated:
        show_auth_router()
    else:
        main_app()

if __name__ == "__main__":
    main()

