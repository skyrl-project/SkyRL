"""Tokenization related utilities"""

from transformers import (
    AutoConfig,
    AutoProcessor,
    AutoTokenizer,
    PreTrainedTokenizerFast,
)

# Arguments that say where the tokenizer was loaded from; the config is loaded from the same place.
_CONFIG_LOCATION_KWARGS = ("subfolder", "revision", "token", "cache_dir", "local_files_only", "trust_remote_code")


def _config_eos_token_ids(model_name_or_path, tokenizer_kwargs) -> list:
    """The model config's ``eos_token_id`` (or its text config's), as a list; empty if none."""
    config_kwargs = {k: tokenizer_kwargs[k] for k in _CONFIG_LOCATION_KWARGS if k in tokenizer_kwargs}
    try:
        config = AutoConfig.from_pretrained(model_name_or_path, **config_kwargs)
    except (OSError, ValueError):
        return []
    eos = getattr(config, "eos_token_id", None)
    if eos is None:
        eos = getattr(config.get_text_config(), "eos_token_id", None)
    if eos is None:
        return []
    return list(eos) if isinstance(eos, (list, tuple)) else [eos]


def _default_pad_token(tokenizer, model_name_or_path, tokenizer_kwargs) -> None:
    """Sets the pad token, if the tokenizer has none, to its EOS token, else to the first of the model
    config's EOS ids that is in the tokenizer's vocabulary (some models define their stop token only in
    config.json). Padded positions are masked out, so any real token works."""
    if tokenizer.pad_token_id is not None:
        return
    if tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        tokenizer.pad_token = tokenizer.eos_token
        return
    for pad_id in _config_eos_token_ids(model_name_or_path, tokenizer_kwargs):
        pad_token = tokenizer.convert_ids_to_tokens(pad_id)
        if pad_token is not None:
            tokenizer.pad_token_id = pad_id
            tokenizer.pad_token = pad_token
            return
    raise ValueError(
        f"{model_name_or_path!r} defines no pad token and no EOS token in its tokenizer, and no EOS token id "
        "in its model config that the tokenizer knows, so batches cannot be padded. Set `pad_token` in its "
        "tokenizer_config.json."
    )


def get_tokenizer(model_name_or_path, **tokenizer_kwargs) -> AutoTokenizer:
    """Gets tokenizer for the given base model with the given parameters

    Sets the pad token ID to EOS token ID if `None`; else to the model config's ``eos_token_id``"""
    tokenizer_kwargs.setdefault("trust_remote_code", True)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, **tokenizer_kwargs)
    except NotImplementedError:
        # Some repos (e.g. zai-org/GLM-4.7-Flash) declare
        # tokenizer_class="PreTrainedTokenizer" (the abstract slow base) in
        # tokenizer_config.json. Under transformers>=5, PreTrainedTokenizer.__init__
        # eagerly calls get_vocab() and crashes. Fall back to the fast tokenizer.
        tokenizer_kwargs.pop("use_fast", None)
        tokenizer = PreTrainedTokenizerFast.from_pretrained(model_name_or_path, **tokenizer_kwargs)
    _default_pad_token(tokenizer, model_name_or_path, tokenizer_kwargs)
    return tokenizer


def check_is_vlm(model_config_or_path) -> bool:
    """Returns True if the model config declares a non-null ``vision_config``.

    Accepts either an already-loaded ``PretrainedConfig`` or a model name/path.
    Passing the config avoids a redundant ``AutoConfig.from_pretrained`` round-trip
    when the caller already holds it."""
    if isinstance(model_config_or_path, str):
        model_config = AutoConfig.from_pretrained(model_config_or_path, trust_remote_code=True)
    else:
        model_config = model_config_or_path
    return hasattr(model_config, "vision_config") and getattr(model_config, "vision_config") is not None


def get_processor(model_name_or_path, **tokenizer_kwargs) -> AutoProcessor:
    """Gets processor for the given base model with the given parameters

    Sets the pad token ID to EOS token ID if `None`; else to the model config's ``eos_token_id``"""
    tokenizer_kwargs.setdefault("trust_remote_code", True)
    processor = AutoProcessor.from_pretrained(model_name_or_path, **tokenizer_kwargs)
    _default_pad_token(processor.tokenizer, model_name_or_path, tokenizer_kwargs)
    return processor
