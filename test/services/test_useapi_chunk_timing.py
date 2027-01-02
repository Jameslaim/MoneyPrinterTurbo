"""Use independent decoded samples to check caption boundaries at TTS part joins."""
import shutil
import subprocess

import pytest

from app.providers.tts import useapi
from app.services import voice
from app.utils import utils
from app.utils.subtitle_reader import moviepy_subtitles


def _ffmpeg(*args, stdout=subprocess.PIPE):
    command = [utils.get_ffmpeg_binary(), "-nostdin", "-v", "error", "-y"]
    return subprocess.run([*command, *map(str, args)], stdout=stdout, check=True).stdout


def _sample_count(path):
    data = _ffmpeg("-i", path, "-vn", "-ac", "1", "-ar", "24000", "-f", "s16le", "-")
    return len(data) // 2


@pytest.mark.parametrize("case", ["missing_header", "reversed", "stored_header"])
def test_kling_part_captions_track_the_joined_audio(tmp_path, monkeypatch, case):
    first, second = tmp_path / "first.mp3", tmp_path / "second.mp3"
    # A variable-bitrate stream with a quiet start has a very different
    # estimated duration if written to a non-seekable output.
    source = "aevalsrc='if(lt(t,2),0,0.35*sin(2*PI*631*t)+0.15*(random(0)-0.5))':s=24000:d=6"
    options = ["-f", "lavfi", "-i", source, "-c:a", "libmp3lame", "-q:a", "4"]
    if case == "stored_header":
        _ffmpeg(*options, first)
    else:
        with first.open("wb") as target:
            _ffmpeg(*options, "-f", "mp3", "pipe:1", stdout=target)
    _ffmpeg("-f", "lavfi", "-i", "sine=frequency=1171:sample_rate=24000:duration=3",
            "-c:a", "libmp3lame", "-q:a", "4", second)
    inputs = [second, first] if case == "reversed" else [first, second]
    original = [file.read_bytes() for file in inputs]
    counts = list(map(_sample_count, inputs))
    parts = [
        "First narration uses this deliberately chosen marker sequence.",
        "Second part uses another distinct marker to check the transition.",
    ]
    calls = []

    def local_response(text, speaker, output, **kwargs):
        calls.append(text)
        shutil.copyfile(inputs[len(calls) - 1], output)

    monkeypatch.setattr(useapi, "KLING_TTS_CHUNK_SECONDS", 4.5)
    monkeypatch.setattr(useapi, "kling_tts", local_response)
    output, captions = tmp_path / "audio.mp3", tmp_path / "caption.srt"
    text = " ".join(parts)
    maker = voice.tts(text, "useapi-kling:fixture", 1.0, str(output))
    assert maker is not None and calls == parts
    assert _sample_count(output) == sum(counts)
    voice.create_subtitle(maker, text, str(captions))
    cues = moviepy_subtitles(str(captions))
    assert len(cues) == 2
    assert cues[0][1] == parts[0][:-1]
    assert cues[1][1] == parts[1][:-1]
    # The second request's audio actually begins at this independently
    # measured PCM sample boundary, not at a fraction of an estimated length.
    assert cues[0][0][1] == pytest.approx(counts[0] / 24000, abs=0.025)
    assert cues[1][0][0] == pytest.approx(counts[0] / 24000, abs=0.025)
    assert [file.read_bytes() for file in inputs] == original


def test_decoded_part_durations_do_not_escape_a_failed_join(tmp_path):
    source = tmp_path / "source.wav"
    _ffmpeg("-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono", "-t", "0.1", source)
    previous = tmp_path / "audio.mp3"
    previous.write_bytes(b"previous narration")
    durations = []
    assert not voice._concat_audio_files(
        [str(source), str(tmp_path / "missing.wav")], str(previous),
        decoded_durations=durations,
    )
    assert durations == []
    assert previous.read_bytes() == b"previous narration"


def test_decoded_part_durations_follow_actual_resampling_and_channel_count(tmp_path):
    first, second = tmp_path / "first.wav", tmp_path / "second.wav"
    _ffmpeg("-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "0.123", first)
    _ffmpeg("-f", "lavfi", "-i", "anullsrc=r=24000:cl=stereo", "-t", "0.256", second)
    output = tmp_path / "joined.wav"
    counts = [_sample_count(first), _sample_count(second)]
    durations = []
    assert voice._concat_audio_files(
        [str(first), str(second)], str(output), channels=2, decoded_durations=durations,
    )
    assert durations == [count / 24000 for count in counts]
    assert _sample_count(output) == sum(counts)
