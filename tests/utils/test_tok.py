import pytest
from tokenizers import Tokenizer, models
from transformers import LlamaConfig, PreTrainedTokenizerFast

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


def test_no_pad_or_eos_anywhere_raises_at_load(tmp_path):
    path = _save_tokenizer(tmp_path)
    LlamaConfig(vocab_size=4, bos_token_id=None, eos_token_id=None).save_pretrained(path)
    with pytest.raises(ValueError, match="no pad token and no EOS token"):
        get_tokenizer(path)
