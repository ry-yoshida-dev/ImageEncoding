from enum import StrEnum


class ClipArchitecture(StrEnum):
    """
    Models of ``transformers`` built as CLIP, by the ``model_type`` of their configuration.

    Attributes
    ----------
    CLIP : str
        CLIP by OpenAI, and the OpenCLIP, MetaCLIP and DFN weights converted to it.
    METACLIP_2 : str
        MetaCLIP 2, with a multilingual tokenizer.
    """

    CLIP = "clip"
    METACLIP_2 = "metaclip_2"
