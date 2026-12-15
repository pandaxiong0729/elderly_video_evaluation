import io
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import clips_tools as clips


class ClipTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.out = self.root / "out"

    def test_millisecond_round_trip_and_carry(self):
        for stamp in ("00:00:03,001", "00:00:59,999", "01:02:03,004"):
            with self.subTest(stamp=stamp):
                self.assertEqual(clips.seconds_to_srt_time(clips.parse_srt_time(stamp)), stamp)
        self.assertEqual(clips.seconds_to_srt_time(59.9999), "00:01:00,000")

    def test_invalid_durations_are_rejected(self):
        for duration in (0, -1, float("inf"), float("nan")):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                clips.group_segments_by_clips([(1.0, 2.0, "测试")], duration)

    def test_cli_rejects_invalid_duration_before_looking_for_data(self):
        for duration in ("0", "-1", "inf", "nan"):
            with self.subTest(duration=duration):
                run = subprocess.run(
                    [sys.executable, str(Path(clips.__file__).resolve()), "--clip_duration", duration],
                    cwd=self.root, capture_output=True,
                )
                self.assertEqual(run.returncode, 2)
                self.assertIn(b"--clip_duration", run.stderr)

    def test_clip_omits_cues_beyond_end_and_clamps_last_cue(self):
        (self.root / "test.mp4").touch()
        clips.create_srt_file(
            [(3.0, 5.0, "开始"), (5.0, 8.0, "结尾"), (9.0, 11.0, "过晚"), (31.0, 32.0, "越界")],
            self.root / "test.srt",
        )
        with patch.object(clips, "get_video_duration", return_value=6.0), \
                patch.object(clips, "cut_video_segment") as cut, redirect_stdout(io.StringIO()):
            clips.process_all(self.root, self.root, self.out, self.out)
        cut.assert_called_once()
        self.assertEqual(cut.call_args.args[1:3], (3.0, 6.0))
        self.assertEqual(clips.extract_srt_segments(self.out / "test_000.srt"),
                         [(0.0, 2.0, "开始"), (2.0, 3.0, "结尾")])
        self.assertFalse((self.out / "test_001.srt").exists())

    def test_failed_cut_does_not_export_subtitles_or_overwrite_an_existing_clip(self):
        (self.root / "test.mp4").touch()
        clips.create_srt_file([(1.0, 2.0, "字幕")], self.root / "test.srt")
        self.out.mkdir()
        target = self.out / "test_000.mp4"
        target.write_bytes(b"existing")

        def fail(cmd, **kwargs):
            Path(cmd[-1]).write_bytes(b"partial")
            if kwargs.get("check"):
                raise subprocess.CalledProcessError(1, cmd)
            return subprocess.CompletedProcess(cmd, 1)

        with patch.object(clips, "get_video_duration", return_value=3.0), \
                patch("clips_tools.subprocess.run", side_effect=fail), redirect_stdout(io.StringIO()):
            with self.assertRaises(subprocess.CalledProcessError):
                clips.process_all(self.root, self.root, self.out, self.out)
        self.assertEqual(target.read_bytes(), b"existing")
        self.assertFalse((self.out / "test_000.srt").exists())

    @unittest.skipUnless(shutil.which("ffmpeg"), "需要 FFmpeg 和 libx264")
    def test_cut_between_keyframes_retains_video_and_audio(self):
        source = self.root / "test.mp4"
        target = self.out / "clip.mp4"
        subprocess.run([
            "ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
            "testsrc2=size=64x64:rate=25:duration=4", "-f", "lavfi", "-i",
            "sine=frequency=440:duration=4", "-g", "100", "-c:v", "libx264",
            "-c:a", "aac", str(source),
        ], check=True)
        clips.cut_video_segment(source, 1.12, 2.76, target)
        result = subprocess.run([
            "ffmpeg", "-loglevel", "error", "-i", str(target), "-map", "0:v:0",
            "-f", "framemd5", "-", "-map", "0:a:0", "-f", "null", "-",
        ], check=True, capture_output=True, text=True)
        frames = [line for line in result.stdout.splitlines() if not line.startswith("#")]
        self.assertEqual(len(frames), 41)
