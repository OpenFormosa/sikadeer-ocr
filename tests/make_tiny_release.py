"""Build a tiny random-weight release folder (same layout as the real one) for offline tests.

    python tests/make_tiny_release.py /tmp/tiny-release
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from safetensors.torch import save_model  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402

SPECIAL = ["<unk>", "<s>", "</s>", "<pad>", "<|user_channel|>", "<|assistant_channel|>", "<|image_start|>", "<|image_end|>",
           "<|ocr|>", "<|bbox|>"]
CHARS = list("0123456789-：:王小明電話臺北車站逐行辨識圖中文字將件轉成依閱讀順序輸出各區塊的擷取表單欄位，。{}[]\",abcdefghijklmnopqrstuvwxyz_ \n")


def main(out):
    os.makedirs(os.path.join(out, "barbet"), exist_ok=True)
    vocab = {t: i for i, t in enumerate(SPECIAL + [c for c in dict.fromkeys(CHARS) if c not in SPECIAL])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tok.add_special_tokens(SPECIAL)
    tok.save(os.path.join(out, "barbet", "tokenizer.json"))
    json.dump(dict(model_type="llama", architectures=["LlamaForCausalLM"], vocab_size=len(vocab), hidden_size=64,
                   intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                   max_position_embeddings=4096, tie_word_embeddings=True, bos_token_id=1, eos_token_id=2, pad_token_id=3),
              open(os.path.join(out, "barbet", "config.json"), "w"))
    charset = [c for c in "0123456789-王小明電話臺北車站"]
    json.dump(charset, open(os.path.join(out, "charset.json"), "w"), ensure_ascii=False)
    enc = dict(stem_dims=[8, 16, 32], stage_depths=[1, 1], dim=32, depth=2, heads=4)
    for name in ("config.json", "sikadeer_ocr.json"):  # config.json: the file the Hub counts downloads by
        json.dump(dict(name="SikaDeer-OCR", format_version=1, encoder=enc), open(os.path.join(out, name), "w"))
    from sikadeer_ocr import build
    save_model(build(out, len(charset), enc), os.path.join(out, "model.safetensors"))
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
