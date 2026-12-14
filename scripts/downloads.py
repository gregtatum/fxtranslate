"""
A small streaming-download helper with retries, used by download_model.py and
download_onnx_model.py. Trimmed from mozilla/translations' pipeline/common/downloads.py —
this only keeps the one function those scripts need.
"""

import logging
import os
import time
from pathlib import Path
from typing import Generator, Optional, Union

import requests

logger = logging.getLogger("downloads")


class DownloadException(Exception):
    pass


def stream_download_to_file(url: str, destination: Union[str, Path], timeout_sec=10.0) -> None:
    """
    Streams a download to a file, retrying several times on failure. The destination file
    must not already exist.
    """
    if os.path.exists(destination):
        raise DownloadException(f"That file already exists: {destination}")

    logger.info(f"Destination: {destination}")
    try:
        with open(destination, "wb") as file:
            for chunk in _download_chunks(url, timeout_sec=timeout_sec):
                file.write(chunk)
    except DownloadException:
        Path(destination).unlink()
        raise


def _download_chunks(
    url: str, total_retries=3, timeout_sec=10.0, wait_before_retry_sec=60.0
) -> Generator[bytes, None, None]:
    downloaded_bytes = 0
    chunk_bytes = 8 * 1024
    report_every = 0.05
    next_report_fraction = report_every
    total_bytes = 0
    exception: Optional[Exception] = None

    for retry in range(total_retries):
        if retry > 0:
            logger.error(f"Remaining retries: {total_retries - retry}")

        response = None
        try:
            headers = {"Range": f"bytes={downloaded_bytes}-"} if downloaded_bytes else {}
            response = requests.get(url, headers=headers, stream=True, timeout=timeout_sec)
            response.raise_for_status()

            if not total_bytes and "content-length" in response.headers:
                total_bytes = int(response.headers["content-length"])
                logger.info(f"Download size: {total_bytes:,} bytes")

            for chunk in response.iter_content(chunk_size=chunk_bytes):
                if not chunk:
                    continue
                downloaded_bytes += len(chunk)
                if total_bytes and downloaded_bytes >= next_report_fraction * total_bytes:
                    logger.info(f"{downloaded_bytes / total_bytes * 100.0:.0f}% downloaded")
                    next_report_fraction += report_every
                yield chunk

            logger.info("100% downloaded - Download finished.")
            return
        except requests.exceptions.RequestException as error:
            logger.error(f"A download error occurred: {error}")
            exception = error
        finally:
            if response:
                response.close()

        logger.info(f"Retrying in {wait_before_retry_sec} sec")
        time.sleep(wait_before_retry_sec)

    raise DownloadException("The download failed.") from exception
