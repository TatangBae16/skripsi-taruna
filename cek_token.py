from transformers import AutoTokenizer, AutoConfig
MODEL_PATH = "./Model_Hoax_XLMR_narasi_bersih"  # isi sama dengan MODEL_PATH di app.py
tok = AutoTokenizer.from_pretrained(MODEL_PATH)
cfg = AutoConfig.from_pretrained(MODEL_PATH)
teks = "beredar unggahan foto dari akun facebook uci ega pada 7 4 berisi gus yahya bersama as mengajak umat islam tolak tindakan iran tokoh nu ini ternyata pro as aku pro iran dan palestina pak jangan bilang atas nama umat islam"
enc = tok(teks, truncation=True, max_length=256)
print("jumlah token:", len(enc["input_ids"]))
print(tok.convert_ids_to_tokens(enc["input_ids"]))
print(enc["input_ids"])
print("vocab:", cfg.vocab_size, "| layer:", cfg.num_hidden_layers, "| hidden:", cfg.hidden_size, "| head:", cfg.num_attention_heads)