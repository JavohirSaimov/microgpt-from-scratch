from microgpt.tokenizer import BPETokenizer, CharacterTokenizer


def test_bpe_round_trip(tmp_path):
    text = "Salom! O‘zbek tili — hello 🌍. " * 50
    tokenizer = BPETokenizer.train(text, 300)
    assert tokenizer.decode(tokenizer.encode(text, bos=True, eos=True)) == text
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    assert BPETokenizer.load(path).encode(text) == tokenizer.encode(text)


def test_character_round_trip():
    tokenizer = CharacterTokenizer("salom")
    assert tokenizer.decode(tokenizer.encode("salom")) == "salom"
