import pyaudio
import numpy as np
import whisper
import pyttsx3
import requests

# ========== CONFIG ==========
SAMPLE_RATE = 16000
CHANNELS = 1
FORMAT = pyaudio.paInt16
CHUNK = 1024
RECORD_SECONDS = 5

# ========== INIT TEXT-TO-SPEECH ==========
tts = pyttsx3.init()
tts.setProperty('rate', 150)
voices = tts.getProperty('voices')
tts.setProperty('voice', voices[0].id)

# ========== RECORD AUDIO ==========
def record_audio():
    print("Recording...")
    p = pyaudio.PyAudio()
    stream = p.open(format=FORMAT, channels=CHANNELS,
                    rate=SAMPLE_RATE, input=True,
                    frames_per_buffer=CHUNK)

    frames = [stream.read(CHUNK) for _ in range(int(SAMPLE_RATE / CHUNK * RECORD_SECONDS))]

    print("Recording complete.")
    stream.stop_stream()
    stream.close()
    p.terminate()

    audio_data = b''.join(frames)
    return np.frombuffer(audio_data, np.int16).astype(np.float32) / 32768.0

# ========== TRANSCRIBE ==========
def transcribe_audio(audio_np):
    print("Transcribing...")
    model = whisper.load_model("tiny")
    result = model.transcribe(audio_np)
    print("You said:", result["text"])
    return result["text"]

# ========== CHAT WITH OLLAMA ==========
def chat_with_ollama(prompt):
    print("Thinking...")
    response = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": "llama3",
            "messages": [{"role": "user", "content": prompt}]
        }
    )
    reply = response.json()["message"]["content"]
    print("Bot:", reply)
    return reply

# ========== SPEAK OUT ==========
def speak_text(text):
    print("Speaking...")
    tts.say(text)
    tts.runAndWait()

# ========== MAIN ==========
if __name__ == "__main__":
    print("Voice Assistant Ready (say 'exit' to quit)")
    while True:
        input("Press Enter to speak...")
        audio = record_audio()
        user_text = transcribe_audio(audio)

        if user_text.lower().strip() in ["exit", "quit", "bye"]:
            speak_text("Goodbye!")
            break

        reply = chat_with_ollama(user_text)
        speak_text(reply)
