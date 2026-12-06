import tempfile
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import app


class AlignmentTests(unittest.TestCase):
    def test_cover_uses_auto_reference_draft_after_rejecting_unrelated_lrc(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            original = [
                app.CaptionLine(1, 2, "one", sync_text="one"),
                app.CaptionLine(3, 4, "two\ntranslation", sync_text="two"),
                app.CaptionLine(4, 4, "three", sync_text="three"),
            ]
            report = [{"issues": []}, {"issues": ["inconsistent timing"]}, {"issues": ["invalid timing"]}]

            def move(captions, *args, **kwargs):
                return [app.replace(c, start=c.start + 2, end=c.end + 2) for c in captions], "matched"

            with (
                patch.object(app, "prepare_reference_audio",
                             return_value=(Path("original.wav"), "original", "band", "song")) as prepare,
                patch.object(app, "ffprobe_duration", return_value=9),
                patch.object(app, "fetch_lrclib_synced_lyrics",
                             return_value=("[00:01.00]xxxxx\n[00:02.00]yyyyy\n[00:03.00]zzzzz", "same-title LRC")),
                patch.object(app, "_estimate_untimed_alignment", return_value=(original, report, "cpu")) as force,
                patch.object(app, "align_cover_from_untimed_lyrics") as direct,
                patch.object(app, "extract_alignment_audio"),
                patch.object(app, "warp_captions_with_dtw", side_effect=move),
                patch.object(app, "_cover_vocal_audio", return_value=Path("performance.wav")),
                patch.object(app, "transcribe_vocal_words", return_value=([], "cpu")),
            ):
                captions, status = app.make_cover_captions(
                    Path("video.mp4"), None, "", "band", "song",
                    "one\n\ntwo\ntranslation\n\nthree", "Blank-line blocks", "Line 1",
                    True, "small", "en", False, 10, job,
                )
            direct.assert_not_called()
            prepare.assert_called_once_with(None, "", "band", "song", job)
            self.assertEqual(force.call_args.args[1], Path("original.wav"))
            self.assertTrue(force.call_args.kwargs["draft"])
            self.assertIn("미배치 1줄", status)
            self.assertIn("LRCLIB 가사 불일치", status)
            self.assertEqual([(c.lyric_index, c.start, c.text) for c in captions],
                             [(1, 3, "one"), (2, 5, "two\ntranslation")])
            self.assertIn("두 번 정렬한 시간이 다름", captions[1].review_reason)
            lrc = (job / "original-draft.lrc").read_text(encoding="utf-8")
            self.assertIn("[00:01.00]one", lrc)
            self.assertIn("[00:03.00]two\ntranslation", lrc)
            self.assertNotIn("three", lrc)
            unplaced = app.json.loads((job / "unplaced_reference_lyrics.json").read_text(encoding="utf-8"))
            self.assertEqual([(row["lyric_index"], row["start"]) for row in unplaced], [(3, None)])
            review = app.timeline_rows([*(c.__dict__ for c in captions), *unplaced], "검토 필요")
            self.assertEqual(review[-1][:4], ["3", "", "", "three"])
            self.assertEqual(app.selected_timestamp(unplaced, "검토 필요", SimpleNamespace(index=0)), -1)
            app.write_srt(captions, job / "review.srt")
            self.assertIn("[검토 02]", (job / "review.srt").read_text(encoding="utf-8"))
            app.write_ass(captions, job / "review.ass", "Test", "Arial", 48, "Bottom center",
                          "#FFFFFF", "#000000", 2.5, 1, 70)
            ass = (job / "review.ass").read_text(encoding="utf-8-sig")
            self.assertIn("Style: Review,Arial,48,&H0065D8FF", ass)
            self.assertIn(",Review,,0,0,0,,[검토 02]", ass)

    def test_reference_draft_rejects_mostly_unsupported_matches(self):
        captions = [app.CaptionLine(1, 3, "text"), app.CaptionLine(4, 6, "other")]
        with self.assertRaisesRegex(app.gr.Error, "원곡"):
            app._reference_draft_candidates(captions, [{"issues": ["low word evidence"]}] * 2)

    def test_remote_lrc_cannot_supply_times_for_unrelated_lyrics(self):
        blocks = [app.LyricBlock(text, text) for text in ("quiet skies", "under water")]
        wrong, score, _ = app.verified_lrclib_timing(blocks, "[00:51.00]xxx\n[00:54.00]zzz", 100)
        self.assertEqual(wrong, [])
        self.assertLess(score, 0.60)
        matched, _, _ = app.verified_lrclib_timing(
            blocks, "[00:10.00]quiet skies\n[00:12.00]under water", 100,
        )
        self.assertEqual([caption.start for caption in matched], [10, 12])

    def test_reference_draft_moves_an_inflated_opening_to_first_supported_word(self):
        captions, diagnostics = app._review_reference_trial(
            [app.LyricBlock("long word", "long word")], [
                {"start": 2, "end": 7, "text": "long word", "words": [
                    {"start": 2, "end": 6, "probability": 0.05},
                    {"start": 6, "end": 7, "probability": 0.8},
                ]},
            ], 9,
        )
        self.assertEqual(captions[0].start, 6)
        self.assertIn("stretched onset", diagnostics[0]["issues"])

    def test_opening_plan_requires_local_drift_and_stable_later_offsets(self):
        starts = (2, 8, 13, 18, 21, 24, 42, 44, 50, 53)
        reference = [app.CaptionLine(time, time + 1, "phrase") for time in starts]
        consistent = [app.replace(cue, start=cue.start + 14, end=cue.end + 14) for cue in reference]
        self.assertIsNone(app._plan_cover_opening(reference, consistent, 100))

        mapped_starts = (1.74, 14.58, 22.93, 28, 32.96, 37.28, 56, 58, 64, 67)
        mapped = [app.replace(cue, start=time, end=time + 1) for cue, time in zip(reference, mapped_starts)]
        plan = app._plan_cover_opening(reference, mapped, 100)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.count, 5)
        self.assertEqual(plan.offset, 14)
        self.assertLess(plan.windows[0][0], plan.windows[1][0])
        self.assertGreater(plan.windows[0][1], plan.windows[1][1])
        self.assertIsNone(app._plan_cover_opening(reference[:7], mapped[:7], 100))

        drifting = mapped[:5] + [app.replace(cue, start=cue.start + i * 3, end=cue.end + i * 3)
                                  for i, cue in enumerate(mapped[5:])]
        self.assertIsNone(app._plan_cover_opening(reference, drifting, 100))

    def test_opening_trials_reject_timing_disagreement_and_weak_words(self):
        wide = [app.CaptionLine(14.5, 20, "first line", 0.6),
                app.CaptionLine(22, 25, "second line", 0.34),
                app.CaptionLine(30, 34, "third line", 0.7)]
        narrow = [app.replace(wide[0], start=14), wide[1], app.replace(wide[2], start=31)]
        checks = [{"issues": []} for _ in wide]
        selected, report = app._compare_cover_opening_trials([(wide, checks), (narrow, checks)])
        self.assertEqual(selected, narrow)
        self.assertEqual(report[0]["issues"], [])
        self.assertIn("low opening word evidence", report[1]["issues"])
        self.assertIn("opening trials disagree", report[2]["issues"])
        self.assertEqual(app._compare_cover_opening_trials([(wide, checks)])[1][0]["issues"],
                         ["incomplete opening trial"])

    def test_opening_correction_keeps_suffix_and_wont_force_overlaps(self):
        reference = [app.CaptionLine(t, t + 1, str(t)) for t in (2, 8, 16, 25)]
        mapped = [app.replace(cue, start=t, end=t + 1) for cue, t in zip(reference, (1, 14, 24, 39))]
        plan = app.CoverOpeningPlan(3, 14, ((6, 42), (9, 38)))
        findings = [app.CaptionLine(14, 20, "first"), app.CaptionLine(21, 23, "second"),
                    app.CaptionLine(30, 35, "third")]
        checks = [{"issues": []} for _ in findings]
        fixed, count = app._apply_cover_opening(reference, mapped, plan, findings, checks)
        self.assertEqual(count, 3)
        self.assertEqual([cue.start for cue in fixed], [14, 21, 30, 39])
        self.assertEqual(fixed[0].text, mapped[0].text)
        self.assertEqual(fixed[-1], mapped[-1])
        self.assertEqual(fixed[0].timing_source, "opening-vocal")

        conflicts = [findings[0], app.replace(findings[1], end=26), findings[2]]
        fixed, count = app._apply_cover_opening(
            reference, mapped, plan, conflicts, [{"issues": []}, {"issues": []}, {"issues": ["disagreement"]}],
        )
        self.assertEqual(count, 0)
        self.assertEqual([cue.start for cue in fixed], [1, 14, 24, 39])
        self.assertIn("확인하지 못함", fixed[0].review_reason)

    def test_frozen_opening_requires_cross_check_but_normal_anchors_still_apply_later(self):
        captions = [
            app.CaptionLine(4, 6, "follow the road", sync_text="follow the road"),
            app.CaptionLine(11, 14, "find the light", sync_text="find the light"),
        ]
        words = [app.VocalWord(5, 7, "follow the road", 0.99),
                 app.VocalWord(12, 14, "find the light", 0.99)]
        result = app.align_cover_vocal_anchors(captions, words, 20, frozen_prefix=1)
        self.assertEqual([cue.start for cue in result], [4, 12])
        self.assertEqual([cue.timing_source for cue in result], ["reference", "vocal"])

    def test_blank_line_blocks_ignore_invisible_placeholders(self):
        blocks = app.split_lyric_blocks(
            "original\npronunciation\ntranslation\n\u200b\n\ufeff\n\nnext",
            "Blank-line blocks", "Line 1",
        )
        self.assertEqual([block.text for block in blocks], ["original\npronunciation\ntranslation", "next"])

    def test_untimed_cover_rejects_collapsed_and_unreliable_lines(self):
        blocks = [app.LyricBlock("First line", "First line"), app.LyricBlock("Second line", "Second line")]
        segments = [
            {"text": "First line", "start": 4, "end": 5, "words": [
                {"start": 4, "end": 4, "probability": 0.95},
                {"start": 4, "end": 5, "probability": 0.95},
            ]},
            {"text": "Second line", "start": 6, "end": 11, "words": [
                {"start": 6, "end": 7, "probability": 0.8},
                {"start": 10, "end": 11, "probability": 0.8},
            ]},
        ]
        _, report = app._review_direct_alignment(blocks, segments, 15)
        self.assertIn("uncertain opening word", report[0]["issues"])
        self.assertIn("gap inside line", report[1]["issues"])

    def test_untimed_cover_aligns_to_performance_instead_of_even_spacing(self):
        result = [app.CaptionLine(8, 10, "First line", timing_source="forced")]
        with (
            patch.object(app, "_cover_vocal_audio", return_value=Path("vocals.wav")),
            patch.object(app, "align_cover_from_untimed_lyrics", return_value=(result, "verified")) as direct,
            patch.object(app, "align_blocks_by_activity") as approximate,
        ):
            captions, status = app.make_cover_captions(
                Path("video.mp4"), None, "", "", "", "First line\n\n\u200b",
                "Blank-line blocks", "Line 1", False, "small", "en", False, 20, Path("job"),
            )
        self.assertEqual(captions, result)
        self.assertEqual(status, "verified")
        self.assertEqual(direct.call_args.args[0], [app.LyricBlock("First line", "First line")])
        approximate.assert_not_called()

    def test_whisper_falls_back_if_cuda_fails_during_decoding(self):
        def unavailable_cuda():
            raise RuntimeError("CUDA runtime unavailable")
            yield

        gpu = SimpleNamespace(transcribe=lambda *a, **k: (unavailable_cuda(), None))
        segment = SimpleNamespace(start=1, end=2, text=" test ")
        cpu = SimpleNamespace(transcribe=lambda *a, **k: ([segment], None))
        with (
            patch("ctranslate2.get_cuda_device_count", return_value=1),
            patch("faster_whisper.WhisperModel", side_effect=[gpu, cpu]) as load,
        ):
            recognized = app.transcribe(Path("vocals.wav"), "small", "en")
        self.assertEqual(recognized, [app.WhisperSegment(1, 2, "test")])
        self.assertEqual([call.kwargs["device"] for call in load.call_args_list], ["cuda", "cpu"])

    def test_custom_ass_position_uses_display_aspect_and_anchor(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "custom.ass"
            app.write_ass(
                [app.CaptionLine(1, 3, "Two lines\nTranslation")], file, "Custom style",
                "Bahnschrift", 48, "Custom", "#FFFFFF", "#000000", 2.5, 1, 70,
                x_percent=25, y_percent=65, anchor="7", frame_aspect=9 / 16,
            )
            ass = file.read_text(encoding="utf-8-sig")
        self.assertIn("PlayResX: 608\nPlayResY: 1080", ass)
        self.assertIn("Style: Default,Bahnschrift,48,", ass)
        self.assertIn(",7,28,28,70,1", ass)
        self.assertIn(r"{\pos(152.00,702.00)}Two lines\NTranslation", ass)

    def test_style_preview_uses_the_same_custom_anchor(self):
        preview = app.subtitle_style_preview(
            "Bahnschrift", 48, "Custom", 70, "#FFFFFF", "#000000", 2.5, 1, "Test",
            25, 65, "7", 9 / 16,
        )
        self.assertIn("--aspect:0.5625;--x:25.0%;--y:65.0%;--shift-x:0%;--shift-y:0%", preview)
        self.assertIn("font-family:&quot;Bahnschrift&quot;", preview)
        self.assertEqual(app.subtitle_placement("Custom", 70, -10, 110, "12"), (2, 0, 100))

    def test_video_aspect_accounts_for_phone_rotation(self):
        response = '{"streams":[{"width":1920,"height":1080,"side_data_list":[{"rotation":-90}]}]}'
        with patch.object(app, "run_output", return_value=response):
            self.assertAlmostEqual(app.subtitle_frame_aspect("phone.mp4"), 9 / 16)

    def test_openvino_words_are_used_without_fabricated_confidence(self):
        audio = Path("vocals.wav")
        words = [app.VocalWord(3, 4, "Follow the road", None)]
        with patch.object(app, "_openvino_vocal_words", return_value=words) as recognize:
            self.assertEqual(app.transcribe_vocal_words(audio, "small", "en", "openvino"),
                             (words, "Intel Arc GPU (OpenVINO)"))
        recognize.assert_called_once_with(audio, "small", "en")
        matched = app.align_cover_vocal_anchors([app.CaptionLine(2, 5, "Follow the road")], words, 10)
        rejected = app.align_cover_vocal_anchors([app.CaptionLine(2, 5, "Follow my road")], words, 10)
        self.assertEqual(matched[0].timing_source, "vocal")
        self.assertEqual(rejected[0].start, 2)

    def test_openvino_failure_falls_back_to_faster_whisper(self):
        word = SimpleNamespace(start=2, end=3, word="test", probability=0.8)
        model = SimpleNamespace(transcribe=lambda *a, **k: ([SimpleNamespace(no_speech_prob=0.1, words=[word])], None))
        with (
            patch.object(app, "_openvino_vocal_words", side_effect=RuntimeError("GPU unavailable")),
            patch("ctranslate2.get_cuda_device_count", return_value=0),
            patch("faster_whisper.WhisperModel", return_value=model) as load,
        ):
            words, backend = app.transcribe_vocal_words(Path("vocals.wav"), "small", "en", "openvino")
        self.assertEqual(words, [app.VocalWord(2, 3, "test", 0.8)])
        self.assertIn("CPU", backend)
        self.assertIn("OpenVINO", backend)
        load.assert_called_once_with("small", device="cpu", compute_type="int8")

    def test_stop_cancels_only_the_calling_session(self):
        first, second = Event(), Event()
        with (
            patch.dict(app._active_subtitle_jobs, {"first": first, "second": second}, clear=True),
            patch.object(app.gr, "Info"),
        ):
            app.stop_subtitle_job(SimpleNamespace(session_hash="second"))
        self.assertFalse(first.is_set())
        self.assertTrue(second.is_set())

    def test_cancelled_subtitle_job_leaves_previous_results_alone(self):
        def cancel(_args, stopped):
            stopped.set()
            return None

        request = SimpleNamespace(session_hash="cancel-test")
        with patch.object(app, "_run_subtitle_worker", side_effect=cancel):
            result = app.create_subtitles_for_studio(request)
        self.assertIn("중단", result[4])
        self.assertTrue(all(value == app.gr.skip() for index, value in enumerate(result) if index != 4))
        self.assertNotIn(request.session_hash, app._active_subtitle_jobs)

    def test_demucs_retries_on_cpu_if_intel_execution_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            audio = work / "song.wav"
            arc_python = work / "arc" / "python.exe"

            def demucs(command):
                device = command[command.index("-d") + 1]
                if device == "xpu":
                    self.assertEqual(command[:2], [str(arc_python), "-I"])
                    raise RuntimeError("XPU runtime failed")
                destination = Path(command[command.index("-o") + 1]) / "htdemucs" / "song"
                destination.mkdir(parents=True)
                (destination / "vocals.wav").write_bytes(b"test")

            with (
                patch.object(app, "torch_cuda_available", return_value=False),
                patch.object(app, "intel_demucs_python", return_value=arc_python),
                patch.object(app, "run", side_effect=demucs) as runner,
            ):
                vocals, device = app.separate_vocals_with_device(audio, work)

            self.assertEqual(runner.call_count, 2)
            self.assertIn("CPU", device)
            self.assertIn("XPU", device)
            self.assertTrue(vocals.is_file())

    def test_subtitle_encoding_uses_quick_sync_after_nvenc_fails(self):
        with (
            patch.object(app, "ffmpeg_has_encoder", return_value=True),
            patch.object(app, "run", side_effect=[RuntimeError("NVENC unavailable"), None]) as runner,
        ):
            encoder = app.burn_subtitles(Path("input.mp4"), Path("subtitle.ass"), Path("output.mp4"))

        self.assertEqual(encoder, "h264_qsv GPU")
        self.assertIn("h264_nvenc", runner.call_args_list[0].args[0])
        self.assertIn("h264_qsv", runner.call_args_list[1].args[0])
        self.assertTrue(runner.call_args_list[1].args[0][5].endswith(",format=nv12"))

    def test_cover_uses_local_anchors_and_never_interpolates_across_an_interlude(self):
        captions = [
            app.CaptionLine(start, start + 2, display, sync_text=spoken)
            for start, display, spoken in [
                (2, "First line\nTranslation", "First line"),
                (6, "Brief unheard phrase", "Brief unheard phrase"),
                (10, "Morning comes", "Morning comes"),
                (14, "Before the break", "Before the break"),
                (22, "After the break", "After the break"),
            ]
        ]
        words = [
            app.VocalWord(start, start + 1.2, phrase, 0.95)
            for start, phrase in [(3, "First line"), (12, "Morning comes"), (21, "After the break")]
        ]

        output = app.align_cover_vocal_anchors(captions, words, 30)

        self.assertEqual([caption.start for caption in output], [3, 7.5, 12, 14, 21])
        self.assertEqual([caption.timing_source for caption in output],
                         ["vocal", "interpolated", "vocal", "reference", "vocal"])
        self.assertEqual(output[0].text, captions[0].text)
        app.validate_caption_sequence(output, len(captions))

    def test_cover_flags_ambiguous_repeated_lyrics_and_weak_matches(self):
        captions = [app.CaptionLine(10, 12, "Hold the light"), app.CaptionLine(15, 18, "Follow the road")]
        words = [
            app.VocalWord(8, 9, "Hold the light", 0.95),
            app.VocalWord(12, 13, "Hold the light", 0.96),
            app.VocalWord(16, 17, "Follow the road", 0.30),
        ]

        output = app.align_cover_vocal_anchors(captions, words, 20)

        self.assertEqual([caption.start for caption in output], [10, 15])
        review = app.timeline_rows([caption.__dict__ for caption in output], "검토 필요")
        self.assertEqual([row[0] for row in review], ["1", "2"])

    def test_cover_rejects_a_word_start_stretched_across_a_quiet_gap(self):
        captions = [app.CaptionLine(8.1, 11.8, "Follow the river")]
        words = [
            app.VocalWord(5.75, 8.55, "Follow", 0.85),
            app.VocalWord(8.55, 8.75, "the", 0.9),
            app.VocalWord(8.75, 9.1, "river", 0.95),
        ]

        output = app.align_cover_vocal_anchors(captions, words, 14, [(3.3, 6.4), (8.0, 9.4)])

        self.assertEqual(output[0].start, 8.0)
        self.assertEqual(output[0].timing_source, "vocal")

    def test_cover_preserves_an_audio_reference_when_vocals_already_agree(self):
        captions = [app.CaptionLine(4, 6, "Hold the light"), app.CaptionLine(10, 13, "Follow the river")]
        words = [
            app.VocalWord(3.73, 5.2, "Hold the light", 0.95),
            app.VocalWord(11.2, 12.8, "Follow the river", 0.95),
        ]

        output = app.align_cover_vocal_anchors(captions, words, 15, preserve_reference_within=0.35)

        self.assertEqual([caption.start for caption in output], [4, 11.2])

    def test_cover_lrc_preserves_translation_and_the_interlude_boundary(self):
        captions = app.parse_cover_lrc(
            "[00:01.00] Line one\nTranslation\n\n[00:03.00]\n[00:10.00] Line two", "Line 1"
        )

        self.assertEqual(captions[0].text, "Line one\nTranslation")
        self.assertEqual(captions[0].sync_text, "Line one")
        self.assertAlmostEqual(captions[0].end, 2.95)
        self.assertEqual(captions[1].start, 10)

    def test_cover_lrc_reaches_vocal_alignment_through_the_export_entry_point(self):
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory)
            words = [app.VocalWord(3.2, 4.3, "Follow the river", 0.98)]
            with (
                patch.object(app, "ffprobe_duration", return_value=10),
                patch.object(app, "make_job_dir", return_value=job),
                patch.object(app, "extract_audio"),
                patch.object(app, "detect_vocal_activity", return_value=[]),
                patch.object(app, "transcribe_vocal_words", return_value=(words, "CPU")),
            ):
                _, srt, _, status, _ = app.create_subtitles(
                    "video.mp4", None, None, None, None, "[00:01.00] Follow the river\nTranslation",
                    "Blank-line blocks", "Line 1", app.COVER_MODE, 0, None, True, True,
                    "Keep LRC start, fit end", None, 48, "Bottom center", 70,
                    None, None, 2.5, 1, "small", "en", False, False,
                )
            self.assertIn("보컬 기준점 1/1", status)
            self.assertIsNotNone(srt)
            self.assertIn("00:00:03,200 --> 00:00:04,300\nFollow the river\nTranslation",
                          Path(srt).read_text(encoding="utf-8"))
            self.assertIn("Style: Default,Malgun Gothic,48,&H00FFFFFF,&H000000FF,&H00000000",
                          Path(srt).with_suffix(".ass").read_text(encoding="utf-8-sig"))

    def test_lrclib_autocomplete_accepts_blank_web_fields(self):
        with patch.object(app, "_lrclib_request") as request:
            artist, title, status = app.autocomplete_lrclib_fields(None, None, None)

        self.assertEqual((artist, title), ("", ""))
        self.assertIn("song title is empty", status)
        request.assert_not_called()

    def test_empty_lrc_rows_end_the_previous_caption(self):
        items = app.parse_lrc_items(
            "[00:01.00] first line\n[00:03.00] \n[00:10.00] second line\n[00:16.00] ",
            20.0,
        )

        self.assertEqual(len(items), 2)
        self.assertAlmostEqual(items[0].end, 2.95)
        self.assertAlmostEqual(items[1].end, 15.95)

    def test_more_blocks_than_lrc_rows_are_preserved_and_split(self):
        blocks = [
            app.LyricBlock("first", "first"),
            app.LyricBlock("second", "second"),
            app.LyricBlock("third", "third"),
        ]
        lrc = "[00:01.00] first\n[00:03.00] second third together\n[00:09.00] "

        captions, _score, lrc_count = app.align_blocks_to_lrc(blocks, lrc, 12.0)

        self.assertEqual(lrc_count, 2)
        self.assertEqual([caption.text for caption in captions], ["first", "second", "third"])
        self.assertEqual(len(captions), len(blocks))
        self.assertLess(captions[1].start, captions[2].start)
        self.assertLessEqual(captions[1].end, captions[2].start)
        self.assertEqual([caption.sync_text for caption in captions], ["first", "second", "third"])

    def test_text_matching_handles_skipped_and_split_lrc_rows(self):
        blocks = [
            app.LyricBlock("first", "first"),
            app.LyricBlock("second", "second"),
            app.LyricBlock("part one", "part one"),
            app.LyricBlock("part two", "part two"),
        ]
        lrc = (
            "[00:01.00] first\n"
            "[00:03.00] omitted parenthetical\n"
            "[00:05.00] second\n"
            "[00:07.00] part one part two\n"
            "[00:11.00] "
        )

        captions, score, _lrc_count = app.align_blocks_to_lrc(blocks, lrc, 12.0)

        self.assertGreater(score, 0.8)
        self.assertEqual(len(captions), 4)
        self.assertAlmostEqual(captions[1].start, 5.0)
        self.assertAlmostEqual(captions[2].start, 7.0)
        self.assertLess(captions[2].start, captions[3].start)

    def test_full_song_duplicate_is_removed_without_touching_chorus_repeats(self):
        song = "\n".join(f"line {index} unique lyric content" for index in range(30))
        cleaned, removed = app.remove_duplicate_full_lyrics(song + song)

        self.assertTrue(removed)
        self.assertEqual(cleaned, song)

        chorus_song = song + "\nline 1 unique lyric content\nline 2 unique lyric content"
        unchanged, removed = app.remove_duplicate_full_lyrics(chorus_song)
        self.assertFalse(removed)
        self.assertEqual(unchanged, chorus_song)

    def test_fuzzy_full_song_duplicate_with_joined_boundary_is_removed(self):
        lines = [f"line {index} unique lyric content section" for index in range(30)]
        song = "\n\n".join(lines)
        changed_copy = song.replace("line 2 unique", "line two unique", 1)
        duplicated = song + "\u300c" + changed_copy

        cleaned, removed = app.remove_duplicate_full_lyrics(duplicated)

        self.assertTrue(removed)
        self.assertEqual(cleaned, song)

    def test_alignment_candidate_selection_uses_quality_and_stability(self):
        self.assertEqual(
            app._choose_alignment_method(0.20, 0.19, 2.0, 2.0, 12.0),
            "multiscale",
        )
        self.assertEqual(
            app._choose_alignment_method(0.35, 0.20, 2.0, 2.0, 12.0),
            "legacy",
        )
        self.assertEqual(
            app._choose_alignment_method(0.15, 0.20, 20.0, 2.0, 12.0),
            "legacy",
        )
        self.assertEqual(
            app._choose_alignment_method(0.15, 0.20, 20.0, 19.0, 12.0),
            "invalid",
        )

    def test_forced_timing_requires_two_agreeing_candidates(self):
        caption = app.CaptionLine(10.0, 14.0, "line")
        candidates = [
            app.ForcedTimingCandidate(10.7, 14.4, 0.2, 0.0, "1-6"),
            app.ForcedTimingCandidate(10.9, 14.6, 0.1, 0.0, "1-8"),
        ]

        timing = app._select_forced_timing_consensus(caption, candidates)

        self.assertIsNotNone(timing)
        self.assertAlmostEqual(timing[0], 10.8)
        self.assertAlmostEqual(timing[1], 14.5)

    def test_forced_timing_rejects_disagreement_and_collapsed_words(self):
        caption = app.CaptionLine(10.0, 14.0, "line")
        disagreement = [
            app.ForcedTimingCandidate(8.5, 12.0, 0.3, 0.0, "1-6"),
            app.ForcedTimingCandidate(11.0, 15.0, 0.3, 0.0, "1-8"),
        ]
        collapsed = [
            app.ForcedTimingCandidate(10.2, 13.0, 0.01, 1.0, "1-6"),
            app.ForcedTimingCandidate(10.3, 13.1, 0.02, 1.0, "1-8"),
        ]

        self.assertIsNone(app._select_forced_timing_consensus(caption, disagreement))
        self.assertIsNone(app._select_forced_timing_consensus(caption, collapsed))

    def test_forced_timing_rejects_large_weak_pair_correction(self):
        caption = app.CaptionLine(10.0, 14.0, "line")
        candidates = [
            app.ForcedTimingCandidate(11.4, 15.0, 0.12, 0.0, "1-6"),
            app.ForcedTimingCandidate(11.5, 15.1, 0.12, 0.0, "1-8"),
        ]

        self.assertIsNone(app._select_forced_timing_consensus(caption, candidates))

    def test_forced_timing_allows_large_three_window_local_correction(self):
        caption = app.CaptionLine(119.2, 122.8, "line")
        candidates = [
            app.ForcedTimingCandidate(121.66, 124.0, 0.18, 0.36, "17-24"),
            app.ForcedTimingCandidate(121.64, 124.0, 0.16, 0.36, "19-24"),
            app.ForcedTimingCandidate(121.63, 124.0, 0.16, 0.64, "21-28"),
        ]

        timing = app._select_forced_timing_consensus(caption, candidates)

        self.assertIsNotNone(timing)
        self.assertAlmostEqual(timing[0], 121.65, delta=0.02)

    def test_lrc_text_is_preserved_for_vocal_refinement(self):
        blocks = [app.LyricBlock("雨あめ\ntranslation", "雨あめ")]
        captions, _score, _count = app.align_blocks_to_lrc(
            blocks,
            "[00:01.00] 雨の匂い\n[00:05.00] ",
            8.0,
        )

        self.assertEqual(captions[0].text, "雨あめ\ntranslation")
        self.assertEqual(captions[0].sync_text, "雨の匂い")

    def test_first_line_acoustic_anchor_does_not_shift_later_lines(self):
        caption = app.CaptionLine(0.6, 7.6, "first")
        candidates = [
            app.ForcedTimingCandidate(3.82, 8.2, 0.4, 0.2, "short"),
            app.ForcedTimingCandidate(3.86, 8.3, 0.5, 0.2, "wide"),
        ]

        start = app._select_first_line_acoustic_start(caption, 7.7, candidates)

        self.assertAlmostEqual(start, 3.84)

    def test_first_line_acoustic_anchor_rejects_weak_or_late_consensus(self):
        caption = app.CaptionLine(0.6, 7.6, "first")
        weak = [
            app.ForcedTimingCandidate(3.8, 8.2, 0.1, 0.2, "short"),
            app.ForcedTimingCandidate(3.8, 8.2, 0.1, 0.2, "wide"),
        ]

        self.assertIsNone(app._select_first_line_acoustic_start(caption, 7.7, weak))
        self.assertIsNone(app._select_first_line_acoustic_start(caption, 4.0, [
            app.ForcedTimingCandidate(3.8, 4.2, 0.4, 0.2, "short"),
            app.ForcedTimingCandidate(3.8, 4.2, 0.4, 0.2, "wide"),
        ]))

    def test_interlude_boundary_corrects_both_sides_without_global_shift(self):
        captions = [
            app.CaptionLine(52.4, 55.3, "before"),
            app.CaptionLine(55.4, 60.8, "edge"),
            app.CaptionLine(73.2, 78.5, "after"),
            app.CaptionLine(78.6, 83.9, "later"),
        ]
        before_candidates = [
            app.ForcedTimingCandidate(55.35, 60.35, 0.08, 0.1, "1-2"),
            app.ForcedTimingCandidate(56.59, 60.35, 0.08, 0.1, "2-3"),
            app.ForcedTimingCandidate(57.18, 60.54, 0.06, 0.2, "2-4"),
        ]
        after_candidates = [
            app.ForcedTimingCandidate(60.8, 79.2, 0.2, 0.3, "2-3"),
            app.ForcedTimingCandidate(71.67, 79.2, 0.2, 0.1, "3-4"),
            app.ForcedTimingCandidate(71.69, 79.2, 0.2, 0.1, "3-5"),
        ]

        before = app._select_interlude_boundary_timing(1, captions, before_candidates)
        after = app._select_interlude_boundary_timing(2, captions, after_candidates)

        self.assertIsNotNone(before)
        self.assertAlmostEqual(before[0], 56.59)
        self.assertIsNotNone(after)
        self.assertAlmostEqual(after[0], 71.68)
        self.assertEqual(captions[3].start, 78.6)

    def test_contextual_pair_ignores_current_line_outlier(self):
        caption = app.CaptionLine(108.94, 111.68, "line")
        candidates = [
            app.ForcedTimingCandidate(110.09, 112.81, 0.086, 0.2, "13-20"),
            app.ForcedTimingCandidate(110.62, 112.76, 0.092, 0.1, "17-24"),
            app.ForcedTimingCandidate(107.44, 112.81, 0.074, 0.1, "19-24"),
        ]

        timing = app._select_contextual_pair_timing(18, caption, candidates)

        self.assertIsNotNone(timing)
        self.assertAlmostEqual(timing[0], 110.355)

    def test_contextual_pair_requires_prior_context_and_moderate_confidence(self):
        caption = app.CaptionLine(108.94, 111.68, "line")
        candidates = [
            app.ForcedTimingCandidate(110.1, 112.8, 0.05, 0.1, "13-20"),
            app.ForcedTimingCandidate(110.2, 112.8, 0.05, 0.1, "17-24"),
            app.ForcedTimingCandidate(110.2, 112.8, 0.5, 0.1, "19-24"),
        ]

        self.assertIsNone(app._select_contextual_pair_timing(18, caption, candidates))

    def test_auto_language_uses_the_sync_text_script(self):
        korean = [app.LyricBlock("한국어\ntranslation", "한국어 가사입니다")]
        japanese = [app.LyricBlock("日本語", "これは日本語です")]

        self.assertEqual(app.infer_lyric_language(korean, "auto"), "ko")
        self.assertEqual(app.infer_lyric_language(japanese, "auto"), "ja")
        self.assertEqual(app.infer_lyric_language(korean, "en"), "en")

    def test_lrclib_ranking_tolerates_metadata_variations(self):
        records = [
            {
                "id": 1,
                "trackName": "Cattleya",
                "artistName": "Yorushika",
                "duration": 162,
                "syncedLyrics": "[00:10.00] first\n[00:15.00] second",
            },
            {
                "id": 2,
                "trackName": "Cattleya (Live)",
                "artistName": "Different Artist",
                "duration": 240,
                "syncedLyrics": "[00:10.00] unrelated",
            },
        ]

        ranked = app.rank_lrclib_candidates(
            records,
            "Yorushka",
            "Cattleya (Official Audio)",
            163.0,
            2,
        )

        self.assertEqual(ranked[0][1]["id"], 1)
        self.assertGreater(ranked[0][0], 0.8)

    def test_youtube_metadata_uses_track_fields_and_title_fallback(self):
        self.assertEqual(
            app._reference_metadata_from_payload(
                {"artist": "Yorushika", "track": "Cattleya"},
                "요루시카",
                "카틀레야",
            ),
            ("Yorushika", "Cattleya"),
        )
        self.assertEqual(
            app._reference_metadata_from_payload(
                {
                    "title": "Yorushika - Cattleya (Official Audio)",
                    "channel": "Yorushika - Topic",
                },
                "",
                "",
            ),
            ("Yorushika", "Cattleya"),
        )

    def test_youtube_search_confirms_cross_language_track_and_excludes_reuploads(self):
        official = {
            "id": "abcdefghijk", "title": "Flower", "channel": "\uacf5\uc6d0 gongwon",
            "channel_is_verified": True, "track": "Flower", "artist": "gongwon", "duration": 208,
            "description": "Provided to YouTube by Label\n\nAuto-generated by YouTube.",
        }
        live = {"id": "liveabcdefg", "title": "\uacf5\uc6d0 - \uacf0\ud321\uc774(Flower) Live", "channel": "Broadcaster"}
        lyrics = {**official, "id": "lyricsabcde", "title": "Flower (Lyrics)", "channel": "Reupload"}
        other = {**official, "id": "differentid", "title": "Another Flower", "track": "Another Flower"}
        forged = {**official, "id": "unverified1", "channel": "Reupload", "channel_is_verified": False}
        with patch.object(app, "_youtube_json_rows", side_effect=[
            [lyrics, live, official, other], [official], [official, lyrics, other, forged],
        ]) as lookup:
            found = app._youtube_search_reference("\uacf5\uc6d0", "\uacf0\ud321\uc774")
        self.assertEqual(found, [official])
        self.assertIn('"Flower" official audio', lookup.call_args_list[1].args[0][0])
        self.assertEqual(lookup.call_args_list[2].args[0], [app._reference_url(official["id"])])

    def test_reference_selection_never_changes_user_url_and_prompts_on_multiple_official_versions(self):
        version_one = {"id": "abcdefghijk", "title": "Song", "channel": "Band", "duration": 145}
        version_two = {**version_one, "id": "ABCDEFGHIJK", "album": "Album", "duration": 150}
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(app, "_youtube_search_reference", return_value=[version_one, version_two]) as search,
            patch.object(app, "download_youtube_reference", return_value=Path("youtube.webm")) as download,
            patch.object(app, "extract_alignment_audio"),
        ):
            job = Path(folder)
            manual = app._reference_url("manualvideo")
            _, note, _, _ = app.prepare_reference_audio(None, manual, "Band", "Song", job)
            self.assertIn(manual, note)
            search.assert_not_called()
            download.assert_called_once_with(manual, job / "youtube_reference")
            download.reset_mock()
            with self.assertRaises(app.ReferenceChoiceRequired) as ambiguous:
                app.prepare_reference_audio(None, "", "Band", "Song", job)
            self.assertEqual([url for _, url in ambiguous.exception.choices], [
                app._reference_url(version_one["id"]), app._reference_url(version_two["id"]),
            ])
            download.assert_not_called()
            search.return_value = [version_one]
            _, note, _, _ = app.prepare_reference_audio(None, "", "Band", "Song", job)
            self.assertIn("자동 선택", note)
            download.assert_called_once_with(app._reference_url(version_one["id"]), job / "youtube_reference")

    def test_studio_shows_ambiguous_reference_choices_without_removing_previous_results(self):
        choices = [["Band - Song", "https://www.youtube.com/watch?v=abcdefghijk"]]
        request = SimpleNamespace(session_hash="reference-test")
        with patch.object(app, "_run_subtitle_worker", return_value={
            "status": "choose a version", "reference_choices": choices,
        }):
            result = app.create_subtitles_for_studio(request)
        self.assertEqual(result[0], app.gr.skip())
        self.assertEqual(result[4], "choose a version")
        self.assertTrue(result[-1]["visible"])
        self.assertEqual(result[-1]["choices"], [tuple(choices[0])])

    def test_lrclib_search_extracts_english_title_alias(self):
        variants = app._title_search_variants("カトレア【Cattleya】 | Lyrics")

        self.assertIn("Cattleya", variants)
        self.assertIn("カトレア【Cattleya】", variants)

    def test_transcript_can_select_original_line_from_multiline_block(self):
        blocks = [
            app.LyricBlock(
                text="당신은 알지 못해\nあなたにはわからない",
                sync_text="당신은 알지 못해",
            )
        ]
        segments = [
            app.WhisperSegment(10.0, 13.0, "あなたにはわからない"),
        ]

        selected = app.select_best_block_lines_for_transcript(blocks, segments)

        self.assertEqual(selected[0].sync_text, "あなたにはわからない")

    def test_reference_alignment_falls_back_to_prompted_whisper(self):
        blocks = [
            app.LyricBlock("最初の歌詞", "最初の歌詞"),
            app.LyricBlock("次の歌詞", "次の歌詞"),
        ]
        recognized = [
            app.WhisperSegment(8.0, 11.0, "最初の歌詞"),
            app.WhisperSegment(12.0, 15.0, "次の歌詞"),
        ]

        with patch.object(app, "transcribe", return_value=recognized) as mocked:
            captions, segments, score, status = app.align_blocks_to_reference_without_lrc(
                blocks,
                Path("reference.wav"),
                Path("work"),
                30.0,
                "medium",
                "ja",
                False,
            )

        self.assertEqual(len(captions), 2)
        self.assertEqual(segments, recognized)
        self.assertGreater(score, 0.9)
        self.assertIn("Whisper reference alignment", status)
        self.assertIn("最初の歌詞", mocked.call_args.kwargs["initial_prompt"])


if __name__ == "__main__":
    unittest.main()
