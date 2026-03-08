import os
import librosa
import soundfile as sf

input_folder = "AUDIO_REAL_SHORT"
output_folder = "AUDIO_REAL_SHORTER"

segment_length = 45

os.makedirs(output_folder, exist_ok=True)

for file in os.listdir(input_folder):

    if file.lower().endswith((".wav", ".mp3", ".flac")):

        path = os.path.join(input_folder, file)

        print("Processing:", file)

        audio, sr = librosa.load(path, sr=None)

        segment_samples = segment_length * sr

        total_segments = len(audio) // segment_samples

        for i in range(total_segments):

            start = i * segment_samples
            end = start + segment_samples

            segment = audio[start:end]

            out_file = f"{file.split('.')[0]}_part{i}.wav"

            sf.write(
                os.path.join(output_folder, out_file),
                segment,
                sr
            )

print("Audio splitting completed!")