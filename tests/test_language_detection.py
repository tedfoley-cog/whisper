import os
from unittest.mock import patch

import numpy as np
import pytest

import whisper


@pytest.fixture(scope="module")
def multilingual_model():
    return whisper.load_model("tiny", device="cpu")


@pytest.mark.parametrize(
    "repeats,clip_timestamps,extra_encoder_calls",
    [(3, "0", 0), (1, "0", 1), (3, "0,11", 1), (3, "11", 1)],
)
def test_language_detection_encoder_reuse(
    multilingual_model, repeats, clip_timestamps, extra_encoder_calls
):
    model = multilingual_model
    audio_path = os.path.join(os.path.dirname(__file__), "jfk.flac")
    audio = np.tile(whisper.load_audio(audio_path), repeats)
    options = dict(
        fp16=False, temperature=0, verbose=None, clip_timestamps=clip_timestamps
    )

    with patch.object(model.encoder, "forward", wraps=model.encoder.forward) as encoder:
        expected = model.transcribe(audio, language="en", **options)
        expected_encoder_calls = encoder.call_count + extra_encoder_calls
        encoder.reset_mock()
        result = model.transcribe(audio, **options)

    assert result == expected
    assert encoder.call_count == expected_encoder_calls
