from pathlib import Path
import csv

from sys import argv
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, stft
from math import gcd

AUDIO_DIR = Path(argv[1])
OUTPUT_CSV = AUDIO_DIR / "comparison_metrics.csv"

# Window sizes for multi-resolution spectral comparison
FFT_SIZES = [256, 512, 1024, 2048]
EPSILON = 1e-8


def load_audio(path):
    audio, sample_rate = sf.read(path, dtype="float32")

    # Convert stereo/multichannel audio to mono
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    return audio, sample_rate


def resample_audio(audio, original_rate, target_rate):
    if original_rate == target_rate:
        return audio

    divisor = gcd(original_rate, target_rate)
    return resample_poly(
        audio,
        target_rate // divisor,
        original_rate // divisor,
    ).astype(np.float32)


def spectral_metrics(reference, reconstructed, sample_rate, fft_size):
    hop_size = fft_size // 4

    _, _, ref_stft = stft(
        reference,
        fs=sample_rate,
        nperseg=fft_size,
        noverlap=fft_size - hop_size,
    )

    _, _, out_stft = stft(
        reconstructed,
        fs=sample_rate,
        nperseg=fft_size,
        noverlap=fft_size - hop_size,
    )

    ref_mag = np.abs(ref_stft)
    out_mag = np.abs(out_stft)

    # Log-spectral distance (dB).
    ref_db = 20 * np.log10(ref_mag + EPSILON)
    out_db = 20 * np.log10(out_mag + EPSILON)

    lsd = np.sqrt(np.mean((ref_db - out_db) ** 2))

    # Spectral convergence (L2)
    spectral_convergence = np.linalg.norm(ref_mag - out_mag) / (
        np.linalg.norm(ref_mag) + EPSILON
    )

    # L1-normalized absolute spectral distance
    l1_spectral_distance = np.sum(np.abs(ref_mag - out_mag)) / (
        np.sum(ref_mag) + EPSILON
    )

    return lsd, spectral_convergence, l1_spectral_distance


def compare_audio(input_path, output_path):
    reference, ref_rate = load_audio(input_path)
    reconstructed, out_rate = load_audio(output_path)

    # Use the input sample rate as the comparison rate
    reconstructed = resample_audio(reconstructed, out_rate, ref_rate)

    # Compare the overlapping portion
    # This assumes both recordings start at approximately the same time
    length = min(len(reference), len(reconstructed))

    if length == 0:
        raise ValueError("One of the audio files is empty")

    reference = reference[:length]
    reconstructed = reconstructed[:length]

    # Log-spectral distance, spectral convergence, and L1 distance
    lsd_values = []
    convergence_values = []
    l1_values = []

    for fft_size in FFT_SIZES:
        actual_fft_size = min(fft_size, length)

        if actual_fft_size < 2:
            continue

        lsd, convergence, l1_distance = spectral_metrics(
            reference,
            reconstructed,
            ref_rate,
            actual_fft_size,
        )

        lsd_values.append(lsd)
        convergence_values.append(convergence)
        l1_values.append(l1_distance)

    # Multi-resolution averages
    lsd = float(np.mean(lsd_values))
    spectral_convergence = float(np.mean(convergence_values))
    l1_spectral_distance = float(np.mean(l1_values))

    # Waveform correlation
    if np.std(reference) < EPSILON or np.std(reconstructed) < EPSILON:
        correlation = float("nan")
    else:
        correlation = float(np.corrcoef(reference, reconstructed)[0, 1])

    # Relative RMS error
    relative_rms_error = float(
        np.sqrt(np.mean((reference - reconstructed) ** 2))
        / (np.sqrt(np.mean(reference**2)) + EPSILON)
    )

    return {
        "lsd_db": lsd,
        "spectral_convergence": spectral_convergence,
        "l1_spectral_distance": l1_spectral_distance,
        "correlation": correlation,
        "relative_rms_error": relative_rms_error,
        "duration_input": len(reference) / ref_rate,
        "duration_output": len(reconstructed) / ref_rate,
        "sample_rate": ref_rate,
    }


def main():
    input_files = sorted(
        AUDIO_DIR.glob("input_*.wav"),
        key=lambda p: p.stem.lower(),
    )

    results = []

    print(f"Comparing audio files in {AUDIO_DIR.resolve()}\n")

    for input_path in input_files:
        # Match the suffix case-insensitively
        suffix = input_path.stem[len("input_") :].lower()

        output_candidates = [
            p
            for p in AUDIO_DIR.glob("out_*.wav")
            if p.stem[len("out_") :].lower() == suffix
        ]

        if not output_candidates:
            print(f"[SKIP] No matching output for {input_path.name}")
            continue

        output_path = output_candidates[0]

        try:
            metrics = compare_audio(input_path, output_path)
            results.append(
                {
                    "name": suffix,
                    "input": input_path.name,
                    "output": output_path.name,
                    **metrics,
                }
            )

            print(f"{suffix}")
            print(f"  LSD:                  {metrics['lsd_db']:.3f} dB")
            print(f"  Spectral convergence: {metrics['spectral_convergence']:.4f}")
            print(f"  L1 spectral distance: {metrics['l1_spectral_distance']:.4f}")
            print(f"  Correlation:          {metrics['correlation']:.4f}")
            print(f"  Relative RMS error:   {metrics['relative_rms_error']:.4f}")
            print(
                f"  Duration:             "
                f"{metrics['duration_input']:.2f}s / "
                f"{metrics['duration_output']:.2f}s"
            )
            print()

        except Exception as error:
            print(f"[ERROR] {input_path.name}: {error}")

    if not results:
        print("No comparisons completed")
        return

    # Round numeric metrics to 4 decimal places
    for result in results:
        for key, value in result.items():
            if isinstance(value, (float, np.floating)):
                result[key] = round(float(value), 4)

    # Write CSV
    fieldnames = list(results[0].keys())

    with OUTPUT_CSV.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    # Overall averages
    print("=" * 55)
    print("OVERALL AVERAGES")

    for metric in [
        "lsd_db",
        "spectral_convergence",
        "l1_spectral_distance",
        "correlation",
        "relative_rms_error",
    ]:
        values = np.array([r[metric] for r in results], dtype=float)
        print(f"{metric:25s}: {np.nanmean(values):.4f}")

    print(f"\nCompared {len(results)} audio pairs")
    print(f"CSV saved to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
