import re
import unicodedata

def clean_caption(caption: str) -> str:
    """
    Basic text cleaning for Vietnamese captions.
    """

    if not caption:
        return ""
    
    caption = unicodedata.normalize( "NFC", caption )
    
    caption = str(caption).lower().strip()

    caption = re.sub(r"[^a-zA-ZÀ-ỹ0-9 ]", " ", caption)

    caption = re.sub(r"\s+", " ", caption)
    return caption.strip()

def preprocess_caption(caption: str) -> str:
    """
    Full caption preprocessing pipeline
    """

    caption = clean_caption(caption)
    return caption
