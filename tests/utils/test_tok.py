import pytest
from tokenizers import Tokenizer, models
from transformers import AutoTokenizer, LlamaConfig, PreTrainedTokenizerFast

from skyrl.utils import tok
from skyrl.utils.tok import get_tokenizer


def _save_tokenizer(path, **special_tokens):
    vocab = {"a": 0, "b": 1, "<eos>": 2, "<end_turn>": 3}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="a")), **special_tokens
    )
    tokenizer.save_pretrained(path)
    return str(path)


def test_pad_defaults_to_tokenizer_eos(tmp_path):
    tokenizer = get_tokenizer(_save_tokenizer(tmp_path, eos_token="<eos>"))
    assert (tokenizer.pad_token, tokenizer.pad_token_id) == ("<eos>", 2)


def test_pad_defaults_to_config_eos_when_tokenizer_has_none(tmp_path):
    path = _save_tokenizer(tmp_path)
    LlamaConfig(vocab_size=4, eos_token_id=3).save_pretrained(path)
    tokenizer = get_tokenizer(path)
    assert (tokenizer.pad_token, tokenizer.pad_token_id) == ("<end_turn>", 3)
    assert (tokenizer.eos_token, tokenizer.eos_token_id) == ("<end_turn>", 3)


def test_eos_defaults_to_config_eos_when_tokenizer_has_pad(tmp_path):
    path = _save_tokenizer(tmp_path, pad_token="b")
    LlamaConfig(vocab_size=4, eos_token_id=3).save_pretrained(path)
    tokenizer = get_tokenizer(path)
    assert (tokenizer.pad_token, tokenizer.pad_token_id) == ("b", 1)
    assert (tokenizer.eos_token, tokenizer.eos_token_id) == ("<end_turn>", 3)


def test_pad_without_eos_anywhere_loads(tmp_path):
    tokenizer = get_tokenizer(_save_tokenizer(tmp_path, pad_token="b"))
    assert (tokenizer.pad_token_id, tokenizer.eos_token_id) == (1, None)


def test_pad_skips_config_eos_ids_outside_the_vocab(tmp_path):
    path = _save_tokenizer(tmp_path)
    LlamaConfig(vocab_size=4, eos_token_id=[-1, 6, 3]).save_pretrained(path)
    tokenizer = get_tokenizer(path)
    assert (tokenizer.pad_token, tokenizer.pad_token_id) == ("<end_turn>", 3)


def test_config_eos_outside_the_vocab_raises_at_load(tmp_path):
    path = _save_tokenizer(tmp_path)
    LlamaConfig(vocab_size=4, eos_token_id=6).save_pretrained(path)
    with pytest.raises(ValueError, match="no pad token and no EOS token"):
        get_tokenizer(path)


def test_pad_uses_config_from_the_tokenizer_subfolder(tmp_path):
    LlamaConfig(vocab_size=4, eos_token_id=2).save_pretrained(tmp_path)
    path = _save_tokenizer(tmp_path / "sub")
    LlamaConfig(vocab_size=4, eos_token_id=3).save_pretrained(path)
    tokenizer = get_tokenizer(str(tmp_path), subfolder="sub")
    assert (tokenizer.pad_token, tokenizer.pad_token_id) == ("<end_turn>", 3)


def test_no_pad_or_eos_anywhere_raises_at_load(tmp_path):
    path = _save_tokenizer(tmp_path)
    LlamaConfig(vocab_size=4, bos_token_id=None, eos_token_id=None).save_pretrained(path)
    with pytest.raises(ValueError, match="no pad token and no EOS token"):
        get_tokenizer(path)


class _Processor:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer


@pytest.fixture
def processor_from_tokenizer(monkeypatch):
    # get_processor only touches processor.tokenizer; wrap the saved tokenizer instead of building a real processor.
    monkeypatch.setattr(
        tok.AutoProcessor,
        "from_pretrained",
        lambda path, **kwargs: _Processor(AutoTokenizer.from_pretrained(path)),
    )


def test_processor_pad_defaults_to_config_eos(tmp_path, processor_from_tokenizer):
    path = _save_tokenizer(tmp_path)
    LlamaConfig(vocab_size=4, eos_token_id=3).save_pretrained(path)
    processor = tok.get_processor(path)
    assert (processor.tokenizer.pad_token, processor.tokenizer.pad_token_id) == ("<end_turn>", 3)
    assert processor.tokenizer.eos_token_id == 3


def test_processor_pad_skips_config_eos_ids_outside_the_vocab(tmp_path, processor_from_tokenizer):
    path = _save_tokenizer(tmp_path)
    LlamaConfig(vocab_size=4, eos_token_id=[6, 3]).save_pretrained(path)
    processor = tok.get_processor(path)
    assert (processor.tokenizer.pad_token, processor.tokenizer.pad_token_id) == ("<end_turn>", 3)


def test_processor_no_pad_or_eos_anywhere_raises_at_load(tmp_path, processor_from_tokenizer):
    path = _save_tokenizer(tmp_path)
    LlamaConfig(vocab_size=4, bos_token_id=None, eos_token_id=None).save_pretrained(path)
    with pytest.raises(ValueError, match="no pad token and no EOS token"):
        tok.get_processor(path)
