"""
The Remote Settings production records URL, used by download_model.py and
download_onnx_model.py. Trimmed from mozilla/translations' utils/common/remote_settings.py.
"""

PROD_ENDPOINT = "https://firefox.settings.services.mozilla.com"


def get_prod_records_url(collection: str) -> str:
    return f"{PROD_ENDPOINT}/v1/buckets/main/collections/{collection}/records"
