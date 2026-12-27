from enum import StrEnum


class TextModelInput(StrEnum):
    """
    Tokenizer arrays a text model reads, named as its ``forward`` takes them.

    Attributes
    ----------
    INPUT_IDS : str
        Token ids padded to the text positions, shape (S, L).
    ATTENTION_MASK : str
        One for a token and zero for padding, shape (S, L).
    """

    INPUT_IDS = "input_ids"
    ATTENTION_MASK = "attention_mask"
