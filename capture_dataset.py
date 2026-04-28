"""
Script de captura de dataset LSE
=================================
Graba clips cortos de cada signo con la webcam.
Uso:
    python capture_dataset.py --duration 2.0 --samples 40 --signer tu_nombre
"""

import cv2
import os
import time
import argparse
from datetime import datetime

# ─── Configuración ────────────────────────────────────────────────────────────

WORDS = [
    "hola", "adios", "gracias", "por_favor",
    "si", "no", "bien", "ayuda", "casa", "amigo"
]

FPS = 30  # fps de grabación

# ─── Argumentos ───────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser(description="Captura dataset LSE")
parser.add_argument("--duration", type=float, default=2.0,
                    help="Duración de cada clip en segundos (1.5, 2.0 o 3.0)")
parser.add_argument("--samples", type=int, default=40,
                    help="Número de muestras a grabar por clase")
parser.add_argument("--signer", type=str, default="unknown",
                    help="Nombre del signatario (para organizar el dataset)")
parser.add_argument("--output", type=str, default="data",
                    help="Carpeta raíz donde guardar los vídeos")
parser.add_argument("--word", type=str, default=None,
                    help="Grabar solo una palabra específica (opcional)")
args = parser.parse_args()

DURATION    = args.duration
N_SAMPLES   = args.samples
SIGNER      = args.signer
OUTPUT_DIR  = args.output
WORDS_TO_RECORD = [args.word] if args.word else WORDS

N_FRAMES = int(DURATION * FPS)

# ─── Helpers ──────────────────────────────────────────────────────────────────

def make_dir(path):
    os.makedirs(path, exist_ok=True)
    return path

def draw_overlay(frame, word, sample_idx, total, phase, countdown=None):
    """Dibuja información sobre el frame."""
    h, w = frame.shape[:2]

    # Fondo semitransparente arriba
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 80), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    # Texto principal: palabra
    cv2.putText(frame, word.upper().replace("_", " "),
                (20, 45), cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 2)

    # Progreso
    progress = f"{sample_idx + 1} / {total}"
    cv2.putText(frame, progress,
                (w - 120, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 1)

    # Fase
    if phase == "wait":
        msg = "Preparate... pulsa ESPACIO para grabar"
        color = (100, 200, 255)
    elif phase == "countdown" and countdown is not None:
        msg = f"Grabando en {countdown}..."
        color = (100, 255, 200)
    elif phase == "recording":
        msg = "● GRABANDO"
        color = (0, 80, 255)
        # Círculo rojo parpadeante
        cv2.circle(frame, (w - 30, h - 30), 12, (0, 0, 255), -1)
    elif phase == "done":
        msg = "✓ Guardado"
        color = (0, 255, 100)
    else:
        msg = ""
        color = (255, 255, 255)

    cv2.putText(frame, msg,
                (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    # Barra de duración
    cv2.putText(frame, f"Duracion: {DURATION}s  |  Signer: {SIGNER}",
                (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1)

    return frame

# ─── Grabación de un clip ─────────────────────────────────────────────────────

def record_clip(cap, out_path):
    """Graba exactamente N_FRAMES frames y los guarda en out_path."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    ret, frame = cap.read()
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(out_path, fourcc, FPS, (w, h))

    frames_written = 0
    while frames_written < N_FRAMES:
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(frame)
        frames_written += 1

        # Preview mientras graba
        preview = frame.copy()
        draw_overlay(preview, current_word, current_idx, N_SAMPLES, "recording")
        cv2.imshow("LSE Capture", preview)
        cv2.waitKey(1)

    writer.release()

# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    global current_word, current_idx

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: No se puede abrir la webcam.")
        return

    cap.set(cv2.CAP_PROP_FPS, FPS)

    print(f"\n{'='*50}")
    print(f"  LSE Dataset Capture")
    print(f"  Signatario : {SIGNER}")
    print(f"  Duración   : {DURATION}s por clip")
    print(f"  Muestras   : {N_SAMPLES} por clase")
    print(f"  Palabras   : {len(WORDS_TO_RECORD)}")
    print(f"  Total clips: {N_SAMPLES * len(WORDS_TO_RECORD)}")
    print(f"{'='*50}\n")
    print("Controles:")
    print("  ESPACIO → empezar cuenta atrás y grabar")
    print("  S       → saltar esta muestra")
    print("  Q       → salir\n")

    for word in WORDS_TO_RECORD:
        current_word = word

        # Carpeta: data/<word>/<signer>/
        word_dir = make_dir(os.path.join(OUTPUT_DIR, word, SIGNER))

        # Contar clips ya existentes para continuar desde donde se dejó
        existing = len([f for f in os.listdir(word_dir) if f.endswith(".mp4")])
        start_idx = existing

        print(f"\n── {word.upper().replace('_', ' ')} ──  ({existing} clips ya grabados)")

        i = start_idx
        while i < N_SAMPLES:
            current_idx = i

            # ── Fase espera ──────────────────────────────────────────────────
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = draw_overlay(frame, word, i, N_SAMPLES, "wait")
                cv2.imshow("LSE Capture", frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord(' '):
                    break
                elif key == ord('s'):
                    print(f"  Saltando muestra {i+1}")
                    i += 1
                    break
                elif key == ord('q'):
                    print("\nSaliendo...")
                    cap.release()
                    cv2.destroyAllWindows()
                    return
            else:
                break

            if i >= N_SAMPLES:
                break

            # ── Cuenta atrás 3-2-1 ──────────────────────────────────────────
            for countdown in [3, 2, 1]:
                t_end = time.time() + 1.0
                while time.time() < t_end:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame = draw_overlay(frame, word, i, N_SAMPLES,
                                         "countdown", countdown)
                    cv2.imshow("LSE Capture", frame)
                    cv2.waitKey(1)

            # ── Grabación ────────────────────────────────────────────────────
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"{word}_{SIGNER}_{timestamp}.mp4"
            out_path = os.path.join(word_dir, filename)

            record_clip(cap, out_path)

            # ── Confirmación ─────────────────────────────────────────────────
            t_end = time.time() + 0.5
            while time.time() < t_end:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = draw_overlay(frame, word, i, N_SAMPLES, "done")
                cv2.imshow("LSE Capture", frame)
                cv2.waitKey(1)

            print(f"  [{i+1:02d}/{N_SAMPLES}] Guardado: {filename}")
            i += 1

        print(f"  ✓ {word} completado")

    cap.release()
    cv2.destroyAllWindows()

    # ── Resumen final ────────────────────────────────────────────────────────
    print(f"\n{'='*50}")
    print("  RESUMEN DEL DATASET")
    print(f"{'='*50}")
    total = 0
    for word in WORDS:
        word_dir = os.path.join(OUTPUT_DIR, word)
        if not os.path.exists(word_dir):
            count = 0
        else:
            count = sum(
                len([f for f in os.listdir(os.path.join(word_dir, s))
                     if f.endswith(".mp4")])
                for s in os.listdir(word_dir)
                if os.path.isdir(os.path.join(word_dir, s))
            )
        total += count
        print(f"  {word:<12} {count:>4} clips")
    print(f"{'─'*30}")
    print(f"  {'TOTAL':<12} {total:>4} clips")
    print(f"{'='*50}\n")

if __name__ == "__main__":
    main()