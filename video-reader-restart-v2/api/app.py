import requests
from bs4 import BeautifulSoup
from gtts import gTTS
import os
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from moviepy import AudioFileClip, VideoClip
from dotenv import load_dotenv

app = Flask(__name__, static_folder='../', static_url_path='')
CORS(app)

# Load local .env
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

# OpenClaw Integration
GATEWAY_URL = os.environ.get("GATEWAY_URL", "http://localhost:18789")
GATEWAY_TOKEN = os.environ.get("OPENCLAW_GATEWAY_TOKEN", "")
TELEGRAM_TARGET = os.environ.get("TELEGRAM_TARGET", "")
ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY", "")
ADAM_VOICE_ID = os.environ.get("ELEVENLABS_VOICE_ID", "")

def generate_elevenlabs_audio(text, output_path):
    try:
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{ADAM_VOICE_ID}"
        headers = {
            "Accept": "audio/mpeg",
            "Content-Type": "application/json",
            "xi-api-key": ELEVENLABS_API_KEY
        }
        data = {
            "text": text,
            "model_id": "eleven_turbo_v2",
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.75
            }
        }
        response = requests.post(url, json=data, headers=headers)
        log_path = os.path.join(os.path.dirname(__file__), "elevenlabs_debug.log")
        with open(log_path, "a") as f:
            f.write(f"{time.ctime()}: ElevenLabs Response {response.status_code} - {response.text}\n")
        print(f"ElevenLabs API Response: {response.status_code}")
        if response.status_code == 200:
            with open(output_path, 'wb') as f:
                f.write(response.content)
            return True
        else:
            print(f"ElevenLabs API Error: {response.status_code} - {response.text}")
            return False
    except Exception as e:
        print(f"ElevenLabs Request Failed: {e}")
        return False

def send_to_telegram(file_path, caption):
    if not GATEWAY_TOKEN or not TELEGRAM_TARGET:
        return
    try:
        url = f"{GATEWAY_URL}/api/message"
        headers = {"Authorization": f"Bearer {GATEWAY_TOKEN}"}
        payload = {
            "action": "send",
            "target": TELEGRAM_TARGET,
            "message": caption,
            "filePath": os.path.abspath(file_path)
        }
        requests.post(url, json=payload, headers=headers)
    except Exception as e:
        print(f"Failed to send to Telegram: {e}")

# Supported tld (Top Level Domains) for different accents in gTTS
ACCENTS = {
    "us": "com",      # English (United States)
    "uk": "co.uk",    # English (United Kingdom)
    "au": "com.au",   # English (Australia)
    "ca": "ca",       # English (Canada)
    "in": "co.in",    # English (India)
    "ie": "ie",       # English (Ireland)
    "za": "co.za"     # English (South Africa)
}

def extract_text(url):
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        for script in soup(["script", "style"]):
            script.decompose()
        text = soup.get_text(separator=' ')
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        return '\n'.join(chunk for chunk in chunks if chunk)
    except Exception as e:
        return str(e)

def make_text_frame(t, total_duration, raw_text, size, font):
    img = Image.new('RGB', size, color=(20, 20, 20))
    draw = ImageDraw.Draw(img)
    margin = 60
    width = size[0] - (margin * 2)
    line_height = 70
    y_start = 150 if size[1] > size[0] else 80
    
    # Process text while preserving manual line breaks (\n)
    paragraphs = raw_text.split('\n')
    lines = []
    
    for paragraph in paragraphs:
        if not paragraph.strip():
            lines.append("") # Keep empty lines for spacing
            continue
            
        words = paragraph.split()
        current_line = []
        for word in words:
            test_line = " ".join(current_line + [word])
            if draw.textlength(test_line, font=font) <= width:
                current_line.append(word)
            else:
                lines.append(" ".join(current_line))
                current_line = [word]
        lines.append(" ".join(current_line))
    
    # Calibration: Dynamic Highlight Timing
    # We slightly scale the delay based on total duration to keep longer videos in sync
    # Longer videos tend to drift, so we use a proportional factor.
    sync_factor = 0.98 # Subtly slow down the "visual" clock
    highlight_delay = 1.6 # Base offset
    
    effective_time = max(0, (t * sync_factor) - highlight_delay)
    progress = min(1.0, effective_time / total_duration if total_duration > 0 else 0)
    
    highlight_line_idx = int(progress * len([l for l in lines if l.strip()]))
    
    # Mapping highlight index back to lines including empty ones
    active_line_count = 0
    actual_highlight_idx = 0
    for idx, l in enumerate(lines):
        if l.strip():
            if active_line_count == highlight_line_idx:
                actual_highlight_idx = idx
                break
            active_line_count += 1

    # Scroll Logic: Center the focus point
    visible_area_middle = size[1] / 2
    highlight_y_center = y_start + (actual_highlight_idx * line_height) + (line_height / 2)
    scroll_offset = visible_area_middle - highlight_y_center
    
    # IMPROVEMENT: Ensure we can scroll past the start but never stop before the end
    # We allow the text to move all the way to the top so the last line can be centered.
    scroll_offset = min(0, scroll_offset)

    y_text = y_start + scroll_offset
    for i, line in enumerate(lines):
        # Allow drawing outside the frame for smoother "off-screen" transition,
        # but skip lines that are definitely too far out.
        if y_text > size[1]: break
        if y_text < -line_height: 
            if not line.strip(): y_text += line_height // 2
            else: y_text += line_height
            continue

        if not line.strip():
            y_text += line_height // 2
            continue

        if i == actual_highlight_idx:
            color = (0, 255, 255)
            line_w = draw.textlength(line, font=font)
            draw.rectangle([margin-10, y_text-5, margin + line_w + 10, y_text + line_height-10], fill=(40, 40, 60))
        else:
            color = (180, 180, 180)
        draw.text((margin, y_text), line, font=font, fill=color)
        y_text += line_height
    return np.array(img)

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

def generate_openai_audio(text, output_path):
    if not OPENAI_API_KEY:
        return False
    try:
        url = "https://api.openai.com/v1/audio/speech"
        headers = {
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "Content-Type": "application/json"
        }
        data = {
            "model": "tts-1-hd",
            "input": text,
            "voice": "onyx"
        }
        response = requests.post(url, json=data, headers=headers)
        if response.status_code == 200:
            with open(output_path, 'wb') as f:
                f.write(response.content)
            return True
        else:
            log_path = os.path.join(os.path.dirname(__file__), "openai_debug.log")
            with open(log_path, "a") as f:
                f.write(f"{time.ctime()}: OpenAI Response {response.status_code} - {response.text}\n")
            return False
    except Exception as e:
        print(f"OpenAI Request Failed: {e}")
        return False

@app.route('/api/generate-video', methods=['POST'])
def api_generate_video():
    data = request.json
    text = data.get('text', '')[:2000] # Increased limit for Gemini pastes
    accent_key = data.get('accent', 'us')
    tld = ACCENTS.get(accent_key, 'com')

    format_map = {
        "portrait_tiktok": (720, 1280),
        "landscape_720p": (1280, 720),
        "square_instagram": (720, 720)
    }
    requested_formats = data.get('formats', ['portrait_tiktok'])
    if not isinstance(requested_formats, list):
        requested_formats = ['portrait_tiktok']
    selected = [(name, *format_map[name]) for name in requested_formats if name in format_map]
    if not selected:
        selected = [('portrait_tiktok', *format_map['portrait_tiktok'])]
    
    if not text: return jsonify({"error": "No text provided"}), 400
    
    timestamp = int(time.time())
    audio_path = f"audio_{timestamp}.mp3"
    
    try:
        # Try OpenAI first, then fall back to gTTS
        clean_text_for_tts = text.replace('\n', ' ')
        success = generate_openai_audio(clean_text_for_tts, audio_path)
        
        if not success:
            print("Falling back to gTTS...")
            tts = gTTS(text=clean_text_for_tts, lang='en', tld=tld)
            tts.save(audio_path)
        
        audio = AudioFileClip(audio_path)
        duration = audio.duration
        try:
            font = ImageFont.truetype("arial.ttf", 45)
        except:
            font = ImageFont.load_default()

        outputs = []
        
        for name, w, h in selected:
            filename = f"{name}_{timestamp}.mp4"
            output_path = os.path.join(app.static_folder, filename)
            # Pass the raw text to preserve formatting
            video = VideoClip(lambda t: make_text_frame(t, duration, text, (w, h), font), duration=duration)
            video = video.with_audio(audio)
            video.write_videofile(output_path, fps=8, codec="libx264", audio_codec="aac", preset="ultrafast")
            
            # Proactively send to Telegram
            send_to_telegram(output_path, f"🎬 Render Complete (V2): {name}")
            
            outputs.append({"type": name, "url": "/" + filename})
        
        audio.close()
        if os.path.exists(audio_path): os.remove(audio_path)
        return jsonify({"videos": outputs})
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/version', methods=['GET'])
def api_version():
    return jsonify({"version": "v2", "name": "video-reader-restart-v2"})

@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

if __name__ == '__main__':
    app.run(port=5000)
