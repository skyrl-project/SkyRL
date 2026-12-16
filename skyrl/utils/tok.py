"""Tokenization related utilities"""

from transformers import (
    AutoConfig,
    AutoProcessor,
    AutoTokenizer,
    PreTrainedTokenizerFast,
)

# Arguments that say where the tokenizer was loaded from; the config is loaded from the same place.
_CONFIG_LOCATION_KWARGS = ("subfolder", "revision", "token", "cache_dir", "local_files_only", "trust_remote_code")


def _ensure_eos_and_pad_tokens(tokenizer, model_name_or_path, tokenizer_kwargs) -> None:
    """Sets the EOS token, if the tokenizer has none, to the first of the model config's EOS ids that is in
    the tokenizer's vocabulary (some models define their stop token only in config.json). Then sets the pad
    token, if the tokenizer has none, to the EOS token. Padded positions are masked out, so any real token
    works."""
    if tokenizer.eos_token_id is None:
        config_kwargs = {k: tokenizer_kwargs[k] for k in _CONFIG_LOCATION_KWARGS if k in tokenizer_kwargs}
        try:
            config = AutoConfig.from_pretrained(model_name_or_path, **config_kwargs)
        except (OSError, ValueError):
            config = None
        eos = getattr(config, "eos_token_id", None)
        if eos is None and config is not None:
            eos = getattr(config.get_text_config(), "eos_token_id", None)
        eos_ids = [] if eos is None else list(eos) if isinstance(eos, (list, tuple)) else [eos]
        for eos_id in eos_ids:
            eos_token = tokenizer.convert_ids_to_tokens(eos_id) if eos_id >= 0 else None
            if eos_token is not None:
                # Setting the token also sets `eos_token_id`.
                tokenizer.eos_token = eos_token
                break
    if tokenizer.pad_token_id is not None:
        return
    if tokenizer.eos_token_id is None:
        raise ValueError(
            f"{model_name_or_path!r} defines no pad token and no EOS token in its tokenizer, and no EOS token id "
            "in its model config that the tokenizer knows, so batches cannot be padded. Set `pad_token` in its "
            "tokenizer_config.json."
        )
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.pad_token = tokenizer.eos_token


def get_tokenizer(model_name_or_path, **tokenizer_kwargs) -> AutoTokenizer:
    """Gets tokenizer for the given base model with the given parameters

    Sets the EOS token to the model config's ``eos_token_id`` if `None`, then the pad token to the EOS token if `None`
    """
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
    _ensure_eos_and_pad_tokens(tokenizer, model_name_or_path, tokenizer_kwargs)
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

    Sets the EOS token to the model config's ``eos_token_id`` if `None`, then the pad token to the EOS token if `None`
    """
    tokenizer_kwargs.setdefault("trust_remote_code", True)
    processor = AutoProcessor.from_pretrained(model_name_or_path, **tokenizer_kwargs)
    _ensure_eos_and_pad_tokens(processor.tokenizer, model_name_or_path, tokenizer_kwargs)
    return processor
