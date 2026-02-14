# AI Audio Mashup Engine

A phrase-aware intelligent audio mashup system built in Python.

## Features

- Beat detection
- 4-bar phrase segmentation
- Harmonic similarity scoring
- Energy matching
- Probabilistic transition selection
- Beat-aligned crossfade
- Safe tempo adjustment
- Loudness normalization

## How It Works

1. Extract musical features (tempo, beats, chroma, MFCC)
2. Segment songs into 4-bar phrases
3. Score compatibility between phrases
4. Select best transition probabilistically
5. Beat-align and blend segments
6. Output mashup.wav

## ▶ Usage

python main.py songA.mp3 songB.mp3

## 📦 Installation

pip install -r requirements.txt
