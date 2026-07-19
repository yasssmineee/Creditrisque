from doctr.models import ocr_predictor

_ocr_model = None

def get_ocr_model():
    """Singleton OCR model pour éviter de charger plusieurs fois."""
    global _ocr_model
    if _ocr_model is None:
        _ocr_model = ocr_predictor(pretrained=True)
    return _ocr_model