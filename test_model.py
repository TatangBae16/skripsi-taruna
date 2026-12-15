import time
import torch
from pathlib import Path
from transformers import (
    AutoTokenizer,
    XLMRobertaForSequenceClassification
)

MODEL_PATH = Path(__file__).resolve().parent / "Model_Hoax_XLMR_narasi_bersih"

print("\n=== DIAGNOSTIK MODEL XLM-RoBERTa ===", flush=True)

# 1. Pemeriksaan CUDA
print("\n[1] Memeriksa CUDA...", flush=True)
print("CUDA tersedia:", torch.cuda.is_available(), flush=True)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("Memori GPU:", torch.cuda.mem_get_info(), flush=True)

# 2. Pemeriksaan folder
print("\n[2] Memeriksa folder model...", flush=True)
print("Path:", MODEL_PATH, flush=True)
print("Tersedia:", MODEL_PATH.exists(), flush=True)

if not MODEL_PATH.exists():
    raise FileNotFoundError("Folder model tidak ditemukan!")

# 3. Memuat tokenizer
print("\n[3] Memuat tokenizer...", flush=True)
start = time.perf_counter()

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True
)

print(
    f"Tokenizer berhasil dimuat: {time.perf_counter() - start:.2f} detik",
    flush=True
)

# 4. Memuat model
print("\n[4] Memuat bobot model...", flush=True)
start = time.perf_counter()

model = XLMRobertaForSequenceClassification.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True
)

print(
    f"Model berhasil dimuat: {time.perf_counter() - start:.2f} detik",
    flush=True
)

# 5. Memindahkan model ke GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("\n[5] Memindahkan model ke:", device, flush=True)
start = time.perf_counter()

model.to(device)
model.eval()

if device.type == "cuda":
    torch.cuda.synchronize()

print(
    f"Model siap: {time.perf_counter() - start:.2f} detik",
    flush=True
)

# 6. Pengujian prediksi
print("\n[6] Menguji prediksi...", flush=True)

teks = "Pemerintah mengumumkan kebijakan baru untuk masyarakat."

inputs = tokenizer(
    teks,
    return_tensors="pt",
    truncation=True,
    max_length=256
).to(device)

start = time.perf_counter()

with torch.no_grad():
    outputs = model(**inputs)

if device.type == "cuda":
    torch.cuda.synchronize()

print("Logits:", outputs.logits.cpu().numpy(), flush=True)
print(
    f"Prediksi berhasil: {time.perf_counter() - start:.2f} detik",
    flush=True
)

print("\n=== SEMUA PENGUJIAN BERHASIL ===", flush=True)
