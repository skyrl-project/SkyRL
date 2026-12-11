"""Tokenization related utilities"""

from transformers import (
    AutoConfig,
    AutoProcessor,
    AutoTokenizer,
    PreTrainedTokenizerFast,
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
    if tokenizer.pad_token_id is None:
        # Fall back to EOS: the tokenizer's, else the model config's (some models define their stop
        # token only in config.json). Padded positions are masked out, so any real token works.
        pad_id = tokenizer.eos_token_id
        if pad_id is None:
            try:
                config = AutoConfig.from_pretrained(
                    model_name_or_path, trust_remote_code=tokenizer_kwargs["trust_remote_code"]
                )
            except (OSError, ValueError):
                config = None
            eos = getattr(config, "eos_token_id", None)
            if eos is None and config is not None:
                eos = getattr(config.get_text_config(), "eos_token_id", None)
            pad_id = eos[0] if isinstance(eos, (list, tuple)) and eos else eos
        if pad_id is None:
            raise ValueError(
                f"{model_name_or_path!r} defines no pad token and no EOS token in either its tokenizer or its "
                "model config, so batches cannot be padded. Set `pad_token` in its tokenizer_config.json."
            )
        tokenizer.pad_token_id = pad_id
        tokenizer.pad_token = tokenizer.convert_ids_to_tokens(pad_id)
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
    if processor.tokenizer.pad_token_id is None:
        # Fall back to EOS: the tokenizer's, else the model config's (some models define their stop
        # token only in config.json). Padded positions are masked out, so any real token works.
        pad_id = processor.tokenizer.eos_token_id
        if pad_id is None:
            try:
                config = AutoConfig.from_pretrained(
                    model_name_or_path, trust_remote_code=tokenizer_kwargs["trust_remote_code"]
                )
            except (OSError, ValueError):
                config = None
            eos = getattr(config, "eos_token_id", None)
            if eos is None and config is not None:
                eos = getattr(config.get_text_config(), "eos_token_id", None)
            pad_id = eos[0] if isinstance(eos, (list, tuple)) and eos else eos
        if pad_id is None:
            raise ValueError(
                f"{model_name_or_path!r} defines no pad token and no EOS token in either its tokenizer or its "
                "model config, so batches cannot be padded. Set `pad_token` in its tokenizer_config.json."
            )
        processor.tokenizer.pad_token_id = pad_id
        processor.tokenizer.pad_token = processor.tokenizer.convert_ids_to_tokens(pad_id)
    return processor
