import io
import json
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
            performance = [app.replace(cue, start=cue.start + 2, end=cue.end + 2) for cue in original]

            def estimate(*args, **kwargs):
                if kwargs.get("draft"):
                    return original, report, "cpu"
                return performance, [{"issues": []}, {"issues": [], "method": "context"},
                                     {"issues": ["missing lyric context"]}], "cpu"

            def move(captions, *args, **kwargs):
                return [app.replace(c, start=c.start + 2, end=c.end + 2) for c in captions], "matched"

            with (
                patch.object(app, "prepare_reference_audio",
                             return_value=(Path("original.wav"), "original", "band", "song")) as prepare,
                patch.object(app, "ffprobe_duration", return_value=9),
                patch.object(app, "fetch_lrclib_synced_lyrics",
                             return_value=("[00:01.00]xxxxx\n[00:02.00]yyyyy\n[00:03.00]zzzzz", "same-title LRC")),
                patch.object(app, "_estimate_untimed_alignment", side_effect=estimate) as force,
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
            first, second = force.call_args_list
            self.assertEqual(first.args[1], Path("original.wav"))
            self.assertTrue(first.kwargs["draft"])
            self.assertEqual(second.args[1], Path("performance.wav"))
            self.assertIsNone(second.kwargs["search_hints"])
            self.assertEqual(second.kwargs["catalog_groups"], [(0, 2, 3, 6)])
            self.assertIn("미배치 1줄", status)
            self.assertIn("LRCLIB 가사 불일치", status)
            self.assertEqual([(c.lyric_index, c.start, c.text) for c in captions],
                             [(1, 3, "one"), (2, 5, "two\ntranslation")])
            self.assertEqual(captions[1].timing_source, "context-vocal")
            lrc = (job / "original-draft.lrc").read_text(encoding="utf-8")
            self.assertIn("[00:01.00]one", lrc)
            self.assertIn("[00:03.00]two\ntranslation", lrc)
            self.assertNotIn("three", lrc)
            unplaced = app.json.loads((job / "unplaced_reference_lyrics.json").read_text(encoding="utf-8"))
            self.assertEqual([(row["lyric_index"], row["start"]) for row in unplaced], [(3, None)])
            review = app.timeline_rows([*(c.__dict__ for c in captions), *unplaced], "검토 필요")
            self.assertEqual(review[-1][:4], ["3", "", "", "three"])
            selected, start, end, hint, seek = app.select_timing_cue(
                [*(c.__dict__ for c in captions), *unplaced], "검토 필요", {"duration": 20},
                SimpleNamespace(index=len(review) - 1),
            )
            self.assertEqual((selected, start, end), (3, None, None))
            self.assertIn("예상 위치", hint)
            self.assertGreater(seek, captions[-1].start)
            app.write_srt(captions, job / "review.srt")
            self.assertNotIn("three", (job / "review.srt").read_text(encoding="utf-8"))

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

    def test_catalog_requires_artist_song_album_and_close_reference_duration(self):
        studio = {
            "artistName": "Band 5", "trackName": "Song", "albumName": "Studio Album",
            "duration": 202, "syncedLyrics": "[00:10.00]studio",
        }
        wrong = [
            {**studio, "artistName": "Another Band", "duration": 206},
            {**studio, "albumName": "Studio Album (Live)", "duration": 206},
            {**studio, "duration": 245},
        ]
        with patch.object(app, "search_lrclib_candidates", return_value=([*wrong, studio], "")):
            lyrics, note = app._catalog_lyrics("Band5", "Song", "Studio Album", 206)
        self.assertEqual(lyrics, studio["syncedLyrics"])
        self.assertIn("4.0초", note)
        with patch.object(app, "search_lrclib_candidates", return_value=(wrong, "")):
            with self.assertRaisesRegex(app.gr.Error, "대체하지 않았습니다"):
                app._catalog_lyrics("Band5", "Song", "Studio Album", 206)

    def test_catalog_corrections_keep_text_and_time_paired_and_vocables_blank(self):
        rules = app._catalog_overrides("[replace] kept playing => Keep playing")
        cues = app._catalog_captions(
            "[00:10.00]Kept playing\n[00:12.00]Whoa\n[00:17.00]Next words\n[00:20.00]", 25, rules,
        )
        self.assertEqual(
            [(cue.lyric_index, cue.start, cue.end, cue.text, cue.sync_text) for cue in cues],
            [(1, 10, 12, "Keep playing", "Keep playing"), (3, 17, 20, "Next words", "Next words")],
        )
        self.assertIsNone(app._catalog_overrides("an ordinary manual lyric line"))
        with self.assertRaisesRegex(app.gr.Error, "원문을 찾지"):
            app._catalog_captions("[00:10.00]Wrong lyrics", 25, rules)

    def test_context_export_fills_short_gaps_but_not_between_sections_or_at_tail(self):
        baseline = [
            app.CaptionLine(10, 13, "first", lyric_index=1),
            app.CaptionLine(13, 15, "second", lyric_index=2),
            app.CaptionLine(15.3, 18, "third", lyric_index=4),
            app.CaptionLine(22, 24, "unsung outro", lyric_index=5),
        ]
        local = [app.CaptionLine(10, 12.8, "first"), app.CaptionLine(13, 15.2, "second"),
                 app.CaptionLine(15.4, 18, "third"), baseline[-1]]
        result, unplaced, joined = app._export_cover_context(
            baseline, local, [{"issues": []}] * 3 + [{"issues": ["disagreement"]}],
        )
        self.assertEqual(joined, 1)
        self.assertEqual([c.end for c in result], [13, 15.2, 18])
        self.assertEqual([c.text for c in result], ["first", "second", "third"])
        self.assertEqual([row["lyric_index"] for row in unplaced], [5])

    def test_context_recovers_a_shifted_group_but_not_an_isolated_repeat(self):
        blocks = [app.LyricBlock(str(i), str(i)) for i in range(6)]
        hints = [(10 + 5 * i, 12 + 5 * i) for i in range(6)]
        initial = [app.CaptionLine(a, b, block.text) for (a, b), block in zip(hints, blocks)]
        initial_reports = [{"issues": []}] * 2 + [{"issues": ["disagreement"]}] * 4
        sought = []

        def compare(part, windows):
            sought.append((tuple(block.text for block in part), windows))
            guesses = {"0": 10, "1": 15, "2": 25, "3": 30, "5": 47}
            return ([app.CaptionLine(guesses.get(b.text, 0), guesses.get(b.text, 0) + 2, b.text) for b in part],
                    [{"issues": [] if b.text in guesses else ["missing"]} for b in part])

        cues, reports = app._recover_cover_context(blocks, hints, initial, initial_reports, 58, compare, lambda *_: [])
        self.assertEqual([cue.start for cue, row in zip(cues, reports) if not row["issues"]], [10, 15, 25, 30])
        self.assertEqual([row.get("method") for row in reports[2:4]], ["context", "context"])
        self.assertLess(sought[0][1][0][0], hints[2][0])
        self.assertIn("missing lyric context", reports[5]["issues"])

    def test_context_hints_keep_missing_draft_text_for_performance_search(self):
        blocks = [app.LyricBlock(str(i), str(i)) for i in range(1, 5)]
        first = app.CaptionLine(10, 12, "1", sync_text="1", timing_source="forced", lyric_index=1)
        later = app.CaptionLine(24, 27, "3", sync_text="3", timing_source="forced", lyric_index=3)
        hints = app._complete_context_hints(blocks, [first, later], 35)
        self.assertEqual([(cue.lyric_index, cue.start) for cue in hints], [(1, 10), (2, 17), (3, 24), (4, 29.5)])
        self.assertEqual(hints[1].timing_source, "")

    def test_reference_transcript_recovers_late_repeat_without_inventing_the_middle(self):
        phrases = ("bright morning", "quiet river", "middle words never heard", "turn around",
                   "first chorus arrives", "only the closing verse", "turn around", "last chorus arrives")
        blocks = [app.LyricBlock(phrase, phrase) for phrase in phrases]
        words = []
        for i, at in ((0, 4), (1, 8), (3, 28), (4, 32), (5, 69), (6, 78), (7, 82)):
            for j, word in enumerate(phrases[i].split()):
                words.append(app.VocalWord(at + j * 0.3, at + (j + 1) * 0.3, word, 0.93))
        anchors = app._draft_lyric_anchors(blocks, words, 100)
        self.assertNotIn(2, anchors)
        self.assertEqual((anchors[3].start, anchors[6].start), (28, 78))
        self.assertEqual(anchors[7].start, 82)
        self.assertEqual(len(set(cue.start for cue in anchors.values())), len(anchors))

    def test_music_consensus_only_places_verified_studio_lyrics_in_stable_windows(self):
        studio = [app.CaptionLine(t, t + 2, str(i), 0.9, timing_source="draft-transcript", lyric_index=i)
                  for i, t in enumerate((3, 20, 40, 55), 1)]
        baseline = [app.replace(cue, start=cue.start + 10, end=cue.end + 10) for cue in studio]
        x = app.np.arange(61, dtype=float)
        first = x + 10
        second = first + app.np.where(x < 10, 5.0, app.np.where(x >= 51, 0.35, 0.3))
        checked, reports = app._draft_audio_consensus(
            studio, baseline, baseline, [{"issues": ["no performance words"]}] * 4,
            x, first, second,
        )
        output, missing, _ = app._export_cover_context(baseline, checked, reports)
        self.assertEqual([cue.lyric_index for cue in output], [2, 3, 4])
        self.assertEqual([row["lyric_index"] for row in missing], [1])
        self.assertTrue(all(cue.timing_source == "music-consensus" for cue in output))

    def test_disputed_late_timing_searches_both_candidates_but_needs_lyric_context(self):
        cues = [app.CaptionLine(t, t + 2, str(i), lyric_index=i)
                for i, t in enumerate((4, 8, 30, 34), 1)]
        axis = app.np.arange(50, dtype=float)
        first, second = axis + 5, axis + app.np.where(axis < 20, 5, 11)
        seen = []

        def check(left, right, windows):
            seen.append((left, right, windows))
            return [app.replace(cue, start=cue.start + 9, end=cue.end + 9) for cue in cues[left:right]], [
                {"issues": []} for _ in cues[left:right]
            ]

        reports = [{"issues": []}] * 2 + [{"issues": ["uncertain"]}] * 2
        output, _, found = app._recheck_draft_disagreement(cues, cues, reports, axis, first, second, 66, check)
        self.assertEqual(found, 2)
        self.assertEqual([cue.start for cue in output], [4, 8, 39, 43])
        self.assertEqual(seen[0][0:2], (2, 4))
        self.assertLess(seen[0][2][0][0], 35)
        self.assertGreater(seen[0][2][0][1], 47)
        _, _, isolated = app._recheck_draft_disagreement(
            cues, cues, reports, axis, first, second, 66,
            lambda *_: ([app.replace(cues[2], start=39, end=41)], [{"issues": []}]),
        )
        self.assertEqual(isolated, 0)

    def test_draft_skips_a_long_instrumental_only_when_a_vocal_island_dominates(self):
        regions = [(19, 22), (41, 66)]
        self.assertEqual(app._dominant_vocal_island(regions, 20, 67, 8), (41, 66))
        self.assertIsNone(app._dominant_vocal_island([(21, 33), (42, 54)], 20, 56, 6))
        self.assertIsNone(app._dominant_vocal_island([(44, 46)], 20, 60, 7))

    def test_stable_weak_last_line_needs_a_silent_competing_timing(self):
        studio = app.CaptionLine(25, 28, "a clear farewell", score=0.63)
        cue = app.CaptionLine(48.1, 50.8, studio.text)
        report = {"wide": [48.02, 50.75], "narrow": [48.1, 50.8], "word_probability": 0.12,
                  "issues": ["low word evidence"]}
        timings = [(48, 51), (56, 59)]
        selected = app._audible_timing_choice(studio, cue, report, timings, [(42, 50.4)])
        self.assertIsNotNone(selected)
        self.assertAlmostEqual(selected.end, 50.6)
        self.assertIsNone(app._audible_timing_choice(studio, cue, report, timings, [(42, 50.4), (56, 59)]))
        self.assertIsNone(app._audible_timing_choice(studio, cue, {**report, "wide": [51, 54]}, timings, [(42, 51)]))

    def test_wordless_chorus_cuts_only_overlap_and_keeps_neighboring_sung_line(self):
        captions = [app.CaptionLine(1, 5, "real words", lyric_index=1),
                    app.CaptionLine(5, 6.8, "a recorded repeat", lyric_index=2),
                    app.CaptionLine(7, 9, "new words", lyric_index=3)]
        def words(start, end):
            return [app.VocalWord(start, end, "ohhh", 0.87).__dict__]
        placed, missed, edits = app._wordless_caption_guard(captions, [[words(4.4, 6.9), words(4.5, 7.0)]])
        self.assertEqual([(cue.lyric_index, cue.start, cue.end) for cue in placed], [(1, 1, 4.5), (3, 7, 9)])
        self.assertEqual([row["lyric_index"] for row in missed], [2])
        self.assertEqual(len(edits), 2)

    def test_chorus_does_not_restore_an_interpolated_repeat_without_performance_words(self):
        cue = app.CaptionLine(4, 7, "come back home", timing_source="interpolated", lyric_index=2)
        words = [[[], [app.VocalWord(4.1, 5.3, "mm", 0.5).__dict__]]]
        kept, removed, changes = app._wordless_caption_guard([cue], words, repeat_keys={"comebackhome"})
        self.assertFalse(kept)
        self.assertEqual(removed[0]["lyric_index"], 2)
        self.assertEqual(changes[0]["reason"], "unsupported-repeat")
        sung = app.VocalWord(4.2, 5.1, "come back", 0.92).__dict__
        kept, removed, _ = app._wordless_caption_guard([cue], [[[sung], []]], repeat_keys={"comebackhome"})
        self.assertEqual(kept, [cue])
        self.assertFalse(removed)

    def test_wordless_guard_flags_a_line_when_only_one_analysis_detects_humming(self):
        cue = app.CaptionLine(4, 6, "Come back home", timing_source="music-consensus", lyric_index=1)
        one_view = [app.VocalWord(4, 6, "ohhh", 0.9).__dict__]
        kept, removed, _ = app._wordless_caption_guard([cue], [[one_view, []]], keep_uncertain=True)
        self.assertFalse(removed)
        self.assertEqual([line.text for line in kept], [cue.text])
        self.assertTrue(kept[0].review_reason)

    def test_live_words_override_agreeing_humming_transcripts(self):
        cue = app.CaptionLine(4, 8, "Wait for me by the river", timing_source="music-consensus", lyric_index=1)
        hum = [app.VocalWord(start, start + 0.98, "ohhh", 0.9).__dict__ for start in (4, 5, 6, 7)]
        unsupported = [app.VocalWord(4.2, 5.0, "all right", 0.95).__dict__]
        placed, missed, _ = app._wordless_caption_guard(
            [cue], [[hum, hum]], recheck=[[unsupported]], keep_uncertain=True,
        )
        self.assertFalse(placed)
        self.assertEqual(len(missed), 1)

        words = [
            app.VocalWord(4.2, 4.9, "Wait", 0.91).__dict__,
            app.VocalWord(4.9, 5.5, "for", 0.94).__dict__,
            app.VocalWord(5.5, 6.0, "me", 0.96).__dict__,
            app.VocalWord(6.0, 6.9, "near", 0.65).__dict__,
            app.VocalWord(6.9, 7.8, "river", 0.85).__dict__,
        ]
        placed, missed, changes = app._wordless_caption_guard(
            [cue], [[hum, hum]], recheck=[[words]], keep_uncertain=True,
        )
        self.assertEqual(placed, [cue])
        self.assertFalse(missed or changes)

    def test_repeated_tokens_with_collapsed_timestamps_are_not_humming_evidence(self):
        cue = app.CaptionLine(4, 8, "wait for me", timing_source="music-consensus", lyric_index=1)
        loop = [app.VocalWord(4, 6, "ah", 0.75).__dict__,
                *[app.VocalWord(6, 6, "ah", 0.95).__dict__ for _ in range(6)],
                app.VocalWord(6, 8, "ah", 0.98).__dict__]
        placed, missed, changes = app._wordless_caption_guard([cue], [[loop, loop]], keep_uncertain=True)
        self.assertEqual(placed, [cue])
        self.assertFalse(missed or changes)

    def test_two_consistent_lyric_prefixes_leave_a_wordless_pickup_blank(self):
        cue = app.CaptionLine(4, 9, "come here with me", timing_source="context-vocal", lyric_index=1)
        def observations(start, next_word):
            return [app.VocalWord(a, b, w, 0.9).__dict__ for a, b, w in (
                (start, next_word, "come"), (next_word, 6.7, "here"), (6.7, 7.2, "with"), (7.2, 7.5, "me"),
            )]
        views = [[observations(4.3, 6.21), observations(4.98, 6.19)]]
        kept, missed, changes = app._wordless_caption_guard([cue], views, repeat_keys={"comeherewithme"})
        self.assertAlmostEqual(kept[0].start, 4.98)
        self.assertFalse(missed)
        self.assertEqual(len(changes), 1)
        kept, _, _ = app._wordless_caption_guard([cue], [[views[0][0], []]], repeat_keys={"comeherewithme"})
        self.assertEqual(kept, [cue])

    def test_context_search_timeout_does_not_drop_confirmed_neighboring_lines(self):
        blocks = [app.LyricBlock(str(i), str(i)) for i in range(3)]
        hints = [(5, 8), (9, 12), (13, 16)]
        initial = [app.CaptionLine(*hint, block.text, lyric_index=i)
                   for i, (hint, block) in enumerate(zip(hints, blocks), 1)]
        report = [{"issues": []}, {"issues": []}, {"issues": ["inconsistent timing"]}]
        with patch.object(app, "_context_window_results", side_effect=TimeoutError):
            checked, reports = app._recover_cover_context(blocks, hints, initial, report, 20, None, None)
        cues, unplaced, _ = app._export_cover_context(initial, checked, reports)
        self.assertEqual([cue.lyric_index for cue in cues], [1, 2])
        self.assertEqual([row["lyric_index"] for row in unplaced], [3])

    def test_low_word_scores_need_a_three_line_timing_agreement(self):
        cues = [app.CaptionLine(i * 4, i * 4 + 3, str(i), lyric_index=i) for i in range(1, 6)]
        reports = [{"issues": ["low word evidence"], "word_probability": 0.27,
                    "wide": [cue.start - 0.10, cue.end], "narrow": [cue.start, cue.end]}
                   for cue in cues]
        reports[3]["wide"][0] -= 2
        placed, missed, _ = app._export_cover_context(cues, cues, reports)
        self.assertEqual([cue.lyric_index for cue in placed], [1, 2, 3])
        self.assertTrue(all(cue.timing_source == "context-agreement" for cue in placed))
        self.assertEqual([row["lyric_index"] for row in missed], [4, 5])

    def test_explicit_timing_review_uses_regular_subtitle_style_and_appears_in_timeline(self):
        cue = app.CaptionLine(3, 5, "lyrics", review_reason="timing review", lyric_index=2)
        with tempfile.TemporaryDirectory() as tmp:
            srt_path, ass_path = (Path(tmp) / name for name in ("review.srt", "review.ass"))
            app.write_srt([cue], srt_path)
            app.write_ass([cue], ass_path, "Test", "Arial", 48, "Bottom center",
                          "#FFFFFF", "#000000", 2.5, 1, 70)
            self.assertEqual(srt_path.read_text(encoding="utf-8"), "1\n00:00:03,000 --> 00:00:05,000\nlyrics\n")
            ass = ass_path.read_text(encoding="utf-8-sig")
            self.assertNotIn("Style: Review,", ass)
            self.assertIn(",Default,,0,0,0,,lyrics", ass)
            self.assertEqual(app.timeline_rows([cue.__dict__], "검토 필요")[0][-1], "검토 · timing review")

    def test_bundled_fonts_are_available_to_the_editor_and_subtitle_renderer(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(app, "_bundled_font_names", return_value={"Pretendard JP", "Bundled font"}),
            patch.object(app, "run_output", side_effect=OSError),
        ):
            directory = Path(folder)
            with patch.object(app, "_bundled_subtitle_fonts_dir", return_value=directory):
                names = app.installed_subtitle_fonts.__wrapped__()
                self.assertIn("Pretendard JP", names)
                self.assertIn("Bundled font", names)
                self.assertIn(":fontsdir=", app._subtitle_filter(directory / "test.ass"))

    def test_cover_automatically_loads_verified_catalog_without_manual_lyrics(self):
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder)
            with (
                patch.object(app, "prepare_reference_audio", return_value=(Path("studio.wav"), "official", "Band", "Song")),
                patch.object(app, "ffprobe_duration", return_value=15),
                patch.object(app, "_catalog_reference_metadata", return_value=("Band", "Song", "Album")),
                patch.object(app, "_catalog_lyrics", return_value=("[00:02.00]one\n[00:04.00]two\n[00:06.00]", "verified")),
                patch.object(app, "extract_alignment_audio"),
                patch.object(app, "warp_captions_with_dtw", side_effect=lambda cues, *_a, **_kw: (cues, "mapped")),
                patch.object(app, "_cover_vocal_audio", return_value=Path("vocals.wav")),
                patch.object(app, "_estimate_untimed_alignment", return_value=(
                    [app.CaptionLine(2, 4, "one"), app.CaptionLine(4, 6, "two")], [{"issues": []}] * 2, "cpu",
                )) as estimate,
            ):
                cues, status = app.make_cover_captions(
                    Path("video.mp4"), None, "url", "Band", "Song", "",
                    "Blank-line blocks", "Line 1", True, "small", "en", False, 15, job,
                )
            self.assertEqual([cue.text for cue in cues], ["one", "two"])
            self.assertEqual(estimate.call_args.kwargs["catalog_groups"], [(0, 2, 2, 6)])
            self.assertIn("verified", status)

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

    def test_sparse_reference_opening_uses_stable_audio_map_not_guessed_subtitles(self):
        reference = [app.CaptionLine(start, start + 1, str(i), lyric_index=i)
                     for i, start in enumerate((2, 6, 9, 16), 1)]
        ref_axis = app.np.arange(100, dtype=float)
        mapped = reference[:]
        stable = ref_axis + app.np.where(ref_axis < 20, 0, 12)
        plan = app._plan_sparse_cover_opening(reference, mapped, 120, ref_axis, stable)
        self.assertEqual((plan.count, plan.offset), (4, 12))
        self.assertLess(plan.windows[0][0], plan.windows[1][0])
        self.assertIsNone(app._plan_sparse_cover_opening(reference, mapped, 120, ref_axis, ref_axis * 2))
        self.assertIsNone(app._plan_sparse_cover_opening(reference[1:], mapped[1:], 120, ref_axis, stable))

    def test_verified_opening_takes_priority_over_an_unconfirmed_provisional_neighbor(self):
        source = [app.CaptionLine(t, t + 1, str(i), lyric_index=i) for i, t in enumerate((2, 7, 12), 1)]
        baseline = [app.CaptionLine(t, t + 1, str(i), lyric_index=i)
                    for i, t in enumerate((2, 9, 15, 17, 45), 1)]
        plan = app.CoverOpeningPlan(3, 11, ((5, 36), (8, 32)))
        opening = [app.replace(c, start=t, end=t + 1) for c, t in zip(baseline[:4], (13, 18, 23, 25))]
        report = [{"issues": ["insufficient"]}] * 4 + [{"issues": []}]
        checked, _, count = app._merge_context_opening(source, baseline, plan, baseline, report,
                                                        opening, [{"issues": []}] * 4)
        self.assertEqual(count, 4)
        self.assertEqual([c.start for c in checked], [13, 18, 23, 25, 45])

    def test_detects_prepended_unmatched_audio_but_not_an_outro(self):
        rng = app.np.random.default_rng(7)
        feature_rate = 10
        song = app.np.eye(12, dtype=float)[:, rng.integers(0, 12, 64)].repeat(feature_rate, axis=1)
        extra = app.np.eye(12, dtype=float)[:, rng.integers(0, 12, 12)].repeat(feature_rate, axis=1)
        before = app.np.concatenate((extra, song), axis=1)
        after = app.np.concatenate((song, extra), axis=1)
        self.assertAlmostEqual(app._detect_performance_lead_in(song, before, feature_rate, 18), 12, delta=0.4)
        self.assertEqual(app._detect_performance_lead_in(song, after, feature_rate, 18), 0)

    def test_lead_in_detection_rejects_two_equally_good_starts(self):
        rng = app.np.random.default_rng(19)
        song = app.np.eye(12, dtype=float)[:, rng.integers(0, 12, 49)].repeat(10, axis=1)
        extended = app.np.concatenate((app.np.zeros((12, 80)), song, song), axis=1)
        self.assertEqual(app._detect_performance_lead_in(song, extended, 10, 60), 0)

    def test_dtw_lead_in_uses_shorter_alignment_and_restores_original_timestamps(self):
        ref_features = app.np.ones((12, 2500))
        perf_features = app.np.ones((12, 4000))
        ref_axis = app.np.array([0.0, 49.0])
        performance_axis = app.np.array([0.0, 49.0])
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("librosa.load", side_effect=[(app.np.ones(50 * 22050), 22050),
                                               (app.np.ones(80 * 22050), 22050)]),
            patch.object(app, "_music_sync_features", side_effect=[(ref_features, ref_features),
                                                                   (perf_features, perf_features)]),
            patch.object(app, "_detect_performance_lead_in", return_value=30.0),
            patch.object(app, "_multiscale_dtw_time_map",
                         return_value=(ref_axis, performance_axis, 0, ref_features, ref_features)) as multiscale,
            patch.object(app, "_legacy_dtw_time_map", side_effect=ValueError("unavailable")),
        ):
            output = Path(directory)
            _, mapped, status = app.build_dtw_time_map(Path("reference.wav"), Path("concert.wav"), output)
            report = app.json.loads((output / "alignment_candidates.json").read_text(encoding="utf-8"))
        self.assertEqual(multiscale.call_args.args[2].shape, ref_features.shape)
        self.assertEqual(mapped.tolist(), [30.0, 79.0])
        self.assertEqual(report["performance_lead_in_seconds"], 30.0)
        self.assertIn("정렬에서만 제외", status)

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

    def test_multi_timestamp_lrc_retains_repeated_lyrics_without_inline_timing(self):
        captions = app.parse_cover_lrc(
            "[00:01.00][00:09.00]<00:01.20>Repeated\nTranslation\n[00:04.00] Middle", "Line 1"
        )
        self.assertEqual([cue.start for cue in captions], [1, 4, 9])
        self.assertEqual([cue.text for cue in captions], ["Repeated\nTranslation", "Middle", "Repeated\nTranslation"])

    def test_batch_continues_after_one_failure_and_exports_each_same_named_video(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            results = [(None, None, None, "unavailable", "")]
            for index in range(3):
                job = root / str(index)
                job.mkdir()
                video = job / "same.mp4"
                video.touch()
                rows.append([str(video), "Band", f"Song {index}", "en"])
                if index:
                    srt = job / "result.srt"
                    srt.write_text(f"Video {index}", encoding="utf-8")
                    results.append((None, str(srt), None, "complete", ""))
            destination = root / "external"
            args = (SimpleNamespace(session_hash="test-batch"), rows, app.COVER_MODE, False, "small",
                    "faster-whisper", False, 0.25, str(destination), "Arial", 48, "Bottom center",
                    70, "#FFFFFF", "#000000", 2, 1, 50, 90, "2")
            with patch.object(app, "_run_subtitle_worker", side_effect=results):
                status, downloads, failed_run, review_table = list(app._run_batch_subtitles(*args))[-1]
            self.assertIn("[1/3] 실패", status)
            self.assertIn("[3/3] 완료", status)
            self.assertEqual([row[-1] for row in review_table], ["실패", "완료", "완료"])
            self.assertEqual([Path(item).parent.name for item in downloads], ["1", "2"])
            self.assertEqual(sorted(path.name for path in destination.glob("*.srt")), ["same.srt", "same_2.srt"])
            first_result = root / "0" / "result.srt"
            first_result.write_text("Retried video", encoding="utf-8")
            url = "https://www.youtube.com/watch?v=12345678901"
            with patch.object(app, "_run_subtitle_worker", return_value=(None, str(first_result), None, "complete", "")) as worker:
                _, downloads, retried, _ = list(app._run_batch_subtitles(
                    *args, batch_overrides={rows[0][0]: {"reference_url": url, "lyrics": "수정 가사",
                                                         "lyric_grouping": "Blank-line blocks", "sync_source": "Line 1"}},
                    previous_results=failed_run, retry_index=0,
                ))[-1]
            worker.assert_called_once()
            worker_args = worker.call_args.args[0]
            self.assertEqual(worker_args[:6], (rows[0][0], None, url, "Band", "Song 0", "수정 가사"))
            self.assertEqual(worker_args[6:8], ("Blank-line blocks", "Line 1"))
            self.assertEqual(downloads, [str(first_result), *[result[1] for result in results[1:]]])
            self.assertEqual(retried[rows[1][0]], failed_run[rows[1][0]])
            self.assertEqual((destination / "same_3.srt").read_text(encoding="utf-8"), "Retried video")

    def test_batch_workspace_restores_sources_and_resumes_only_pending_videos(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(app, "DATA_ROOT", Path(directory)):
            root = Path(directory)
            rows = []
            for index in range(3):
                video = root / f"song-{index}.mp4"
                video.touch()
                rows.append([str(video), "Band", f"Song {index}", "en"])
            subtitle = root / "single.srt"
            subtitle.write_text("finish", encoding="utf-8")
            results = {rows[0][0]: {"status": "완료", "log": "completed", "files": [str(subtitle)]},
                       rows[1][0]: {"status": "실패", "log": "failed"},
                       rows[2][0]: {"status": "진행 중", "log": "started"}}
            overrides = {rows[0][0]: {"lyrics": "saved", "reference_url": "saved-url", "source_query": ("Band", "Song 0")}}
            app._save_batch_workspace(rows, overrides, results)
            app._save_batch_settings("Cover vocal anchors", False)
            videos, table, restored_overrides, restored, _, downloads, *settings = app._restore_batch_workspace(None, None)
            self.assertEqual(videos, [row[0] for row in rows])
            self.assertEqual(table[0][5], "saved-url")
            self.assertEqual(restored_overrides[rows[0][0]]["lyrics"], "saved")
            self.assertEqual([row[-1] for row in table], ["완료", "실패", "중단"])
            self.assertEqual(downloads, [str(subtitle)])
            self.assertEqual(settings, ["Cover vocal anchors", False])
            with patch.object(app, "_run_subtitle_worker", return_value=(None, str(subtitle), None, "done", "")) as worker:
                _, _, final, _ = list(app._run_batch_subtitles(
                    SimpleNamespace(session_hash="resume"), rows, app.COVER_MODE, False, "small", "faster-whisper",
                    False, 0, str(root / "exports"), "Arial", 48, "Bottom center", 70, "#FFFFFF", "#000000",
                    2, 1, 50, 90, "2", batch_overrides=restored_overrides, previous_results=restored,
                    resume=True, persist=True,
                ))[-1]
            worker.assert_called_once()
            self.assertEqual(worker.call_args.args[0][0], rows[2][0])
            self.assertEqual(final[rows[0][0]], results[rows[0][0]])
            self.assertEqual(app._read_batch_workspace()["results"][rows[2][0]]["status"], "완료")

    def test_timing_review_places_missing_lyrics_and_updates_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory)
            export = job / "export"
            export.mkdir()
            ass, srt, video = (job / name for name in ("video.ass", "video.srt", "video.mp4"))
            style = dict(title="Review", font="Arial", font_size=42, position="Bottom center",
                         primary_color="#FFFFFF", outline_color="#000000", outline=1, shadow=1, margin_v=60)
            cues = [app.CaptionLine(1, 3, "first", lyric_index=1), app.CaptionLine(6, 8, "last", lyric_index=3)]
            missing = {"start": None, "end": None, "text": "missing", "lyric_index": 2, "review_reason": "찾지 못함"}
            metadata = {"captions": [cue.__dict__ for cue in cues], "unplaced_review": [missing], "ass_style": style}
            app._atomic_json(job / "alignment.json", metadata)
            job_state = {"job_dir": str(job), "video_path": str(video), "ass_path": str(ass), "srt_path": str(srt),
                         "duration": 10, "exports": {"srt": str(export / "video.srt"), "ass": str(export / "video.ass")}}
            result = app.save_timing_review(job_state, 2, 2.75, 6.25, 0, False, "검토 필요", [], {})
            self.assertEqual(result[1], [])
            self.assertEqual([(row["start"], row["end"]) for row in result[0]], [(1, 2.75), (2.75, 6.25), (6.25, 8)])
            self.assertIn("00:00:02,750 --> 00:00:06,250", srt.read_text(encoding="utf-8-sig"))
            self.assertEqual((export / "video.ass").read_bytes(), ass.read_bytes())
            shifted = app.save_timing_review(job_state, 2, None, None, -0.2, False, "전체", [], {}, whole_song=True)
            self.assertAlmostEqual(shifted[0][1]["start"], 2.55)
            self.assertIn("00:00:02,550", (export / "video.srt").read_text(encoding="utf-8-sig"))
            bounded, _, _ = app._retime_captions([app.CaptionLine(0, 4, "full", lyric_index=1).__dict__],
                                                  4, 0, None, None, 0.25)
            self.assertEqual((bounded[0].start, bounded[0].end), (0.25, 4))

    def test_batch_source_review_keeps_manual_edits_and_filters_restricted_references(self):
        def search_lyrics(artist, title):
            return {"candidates": [{"text": f"[00:10.00] {title}", "label": f"{title} LRC"},
                                   {"text": f"{title} alternate", "label": f"{title} 일반 가사"}]}, {}, "", {}, "가사 후보 2개"

        def search_references(artist, title):
            return ({"restrictions": {"blocked": "Premium", title: ""}},
                    {"choices": [("제한", "blocked"), (f"{title} 원곡", title)]}, "", {}, "원곡 검색 완료")

        rows = [["a.mp4", "밴드", "첫 곡", "ko"], ["b.mp4", "밴드", "둘째 곡", "ko"]]
        overrides = {"b.mp4": {"lyrics": "직접 고친 가사", "reference_url": "manual"}}
        with (
            patch.object(app, "search_studio_lyrics", side_effect=search_lyrics),
            patch.object(app, "search_studio_references", side_effect=search_references),
        ):
            table, reviewed = app._batch_review_sources(rows, overrides, {}, -1)
        self.assertEqual(table[0][4:6], ["첫 곡 LRC", "첫 곡 원곡"])
        self.assertEqual(table[1][4:6], ["직접 입력", "manual"])
        self.assertEqual(reviewed["a.mp4"]["reference_candidates"], [("첫 곡 원곡", "첫 곡")])
        self.assertEqual(app._batch_choose_source(0, table, reviewed, "1"), "첫 곡 alternate")
        self.assertEqual(app._batch_choose_source(1, table, reviewed, "1"), "둘째 곡 alternate")
        self.assertEqual(reviewed["b.mp4"]["lyrics"], "직접 고친 가사")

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

    def test_cover_rechecks_performance_when_no_lrc_anchor_is_verified(self):
        fixed = [app.CaptionLine(5, 7, "First line", lyric_index=1, timing_source="vocal")]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(app, "_cover_vocal_audio", return_value=Path("vocals.wav")),
            patch.object(app, "transcribe_vocal_words", return_value=([], "CPU")),
            patch.object(app, "align_cover_from_untimed_lyrics", return_value=(fixed, "verified")) as align,
        ):
            args = (Path("video.mp4"), None, "", "", "", "[00:01.00] First line",
                    "Blank-line blocks", "Line 1", False, "small", "en", False, 10, Path(directory))
            captions, _ = app.make_cover_captions(*args)
            self.assertEqual(captions, fixed)
            self.assertEqual(align.call_args.args[0], [app.LyricBlock("First line", "First line")])
            align.return_value = ([], "unverified")
            with self.assertRaises(app.gr.Error):
                app.make_cover_captions(*args)

    def test_cover_keeps_unconfirmed_reference_only_timing_out_of_export(self):
        words = [app.VocalWord(3, 4, "Follow the river", 0.98)]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(app, "_cover_vocal_audio", return_value=Path("vocals.wav")),
            patch.object(app, "transcribe_vocal_words", return_value=(words, "CPU")),
            patch.object(app, "detect_vocal_activity", return_value=[]),
        ):
            job = Path(directory)
            captions, _ = app.make_cover_captions(
                Path("video.mp4"), None, "", "", "", "[00:01.00] Follow the river\n[00:08.00] Another line",
                "Blank-line blocks", "Line 1", False, "small", "en", False, 12, job,
            )
            self.assertEqual([cue.start for cue in captions], [3])
            review = json.loads((job / "unplaced_reference_lyrics.json").read_text(encoding="utf-8"))
            self.assertEqual([cue["lyric_index"] for cue in review], [2])

    def test_lrclib_lookup_retries_with_catalog_names(self):
        records = [{"artistName": "アスター", "trackName": "青い風", "duration": 200,
                    "syncedLyrics": "[00:05.00] テスト"}]
        with (
            patch.object(app, "_lyric_metadata_pairs", return_value=[("アスター", "青い風")]),
            patch.object(app, "search_lrclib_candidates", side_effect=[([], "no candidates"), (records, "")]) as search,
        ):
            status = app.lookup_lrclib_metadata("아스터", "푸른 바람", "")
        self.assertIn('"アスター - 青い風"', status)
        self.assertIn("음악 카탈로그", status)
        self.assertEqual([call.args for call in search.call_args_list], [("아스터", "푸른 바람"), ("アスター", "青い風")])

    def test_lrclib_lookup_accepts_blank_web_fields(self):
        with patch.object(app, "_lrclib_request") as request:
            status = app.lookup_lrclib_metadata(None, None, None)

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

    def test_official_demo_is_not_used_as_a_studio_reference(self):
        studio = {
            "id": "abcdefghijk", "title": "Song", "track": "Song", "channel": "Band",
            "channel_is_verified": True, "duration": 200,
            "description": "Provided to YouTube by Label\nAuto-generated by YouTube.",
        }
        artist_keys, title_keys = app._reference_names("Band"), app._reference_names("Song")
        self.assertTrue(app._is_official_reference(studio, artist_keys, title_keys))
        for demo_label in ("Demo", "Original Demo", "\ub370\ubaa8", "\u30c7\u30e2"):
            with self.subTest(label=demo_label):
                demo = {**studio, "title": f"Song ({demo_label})", "track": f"Song ({demo_label})"}
                self.assertFalse(app._is_official_reference(demo, artist_keys, title_keys))

    def test_youtube_falls_back_to_distributor_audio_when_first_results_are_demos(self):
        studio = {
            "id": "abcdefghijk", "title": "Song", "track": "Song", "channel": "Band 5",
            "channel_is_verified": True, "duration": 200,
            "description": "Provided to YouTube by Label\nAuto-generated by YouTube.",
        }
        demo = {**studio, "id": "ABCDEFGHIJK", "title": "Song (Demo)", "track": "Song (Demo)"}
        with patch.object(app, "_youtube_json_rows", side_effect=[[demo], [demo, studio], [studio]]) as query:
            self.assertEqual(app._youtube_search_reference("Band5", "Song"), [studio])
        self.assertIn("Band 5 Provided to YouTube by", query.call_args_list[1].args[0][0])
        self.assertEqual(query.call_args_list[2].args[0], [app._reference_url(studio["id"])])

    def test_youtube_reference_search_retries_with_catalog_names(self):
        studio = {
            "id": "abcdefghijk", "title": "Blue Wind", "track": "Blue Wind", "channel": "Aster",
            "channel_is_verified": True, "duration": 200,
            "description": "Provided to YouTube by Label\nAuto-generated by YouTube.",
        }
        with (
            patch.object(app, "_youtube_json_rows", side_effect=[[], [studio], [studio]]) as query,
            patch.object(app, "_lyric_metadata_pairs", return_value=[("Aster", "Blue Wind")]) as catalog,
        ):
            self.assertEqual(app._youtube_search_reference("아스터", "푸른 바람"), [studio])
        catalog.assert_called_once_with("아스터", "푸른 바람", entries=[])
        self.assertIn('Aster "Blue Wind"', query.call_args_list[1].args[0][0])

    def test_youtube_rows_preserve_candidates_when_another_video_is_unavailable(self):
        record = {"id": "abcdefghijk", "title": "Song"}
        result = SimpleNamespace(returncode=1, stdout=json.dumps(record), stderr="Video unavailable")
        with patch.object(app.subprocess, "run", return_value=result):
            self.assertEqual(app._youtube_json_rows(["https://www.youtube.com/watch?v=abcdefghijk"]), [record])
            with self.assertRaises(RuntimeError):
                app.run_output(["program"])

    def test_studio_reference_selection_applies_only_to_the_current_search(self):
        records = [
            {"id": "abcdefghijk", "title": "Song", "channel": "Band", "duration": 200, "album": "Album"},
            {"id": "ABCDEFGHIJK", "title": "Song", "channel": "Band", "duration": 198, "album": "Single"},
        ]
        with patch.object(app, "_youtube_search_reference", return_value=records) as search:
            state, choices, preview, _, _ = app.search_studio_references("Band", "Song")
        search.assert_called_once_with("Band", "Song", include_restricted=True)
        self.assertIn("Album", choices["choices"][0][0])
        self.assertIn(app._reference_url(records[0]["id"]), preview)
        second = app._reference_url(records[1]["id"])
        self.assertEqual(app.apply_studio_reference(state, second, "Band", "Song")[0], second)
        self.assertEqual(app.apply_studio_reference(state, second, "Band", "Another")[0], app.gr.skip())

    def test_restricted_official_reference_can_be_opened_but_not_applied(self):
        page = io.BytesIO(b'<a href="https://www.youtube.com/watch?v=abcdefghijk">Song</a>')
        oembed = io.BytesIO(json.dumps({"title": "Song", "author_name": "Band - Topic"}).encode())
        with (
            patch.object(app.urllib.request, "urlopen", side_effect=[page, oembed]),
            patch.object(app, "_youtube_json_rows", side_effect=RuntimeError("only available to Music Premium members")),
        ):
            available, restricted = app._indexed_youtube_references([("Band", "Song")], {"band"}, {"song"})
        self.assertFalse(available)
        with patch.object(app, "_youtube_search_reference", return_value=restricted):
            state, choices, preview, apply, status = app.search_studio_references("Band", "Song")
        self.assertIn("Music Premium", status)
        url = choices["choices"][0][1]
        self.assertIn(url, preview)
        self.assertFalse(apply["interactive"])
        self.assertEqual(app.apply_studio_reference(state, url, "Band", "Song")[0], app.gr.skip())

    def test_public_reference_requires_the_same_song_and_playable_audio(self):
        lyric_video = {"id": "abcdefghijk", "title": "Band - Song (Lyrics)", "duration": 200,
                       "channel": "Uploader", "formats": [{"acodec": "opus"}]}
        cover = {**lyric_video, "id": "ABCDEFGHIJK", "title": "Band - Song (Cover)"}
        other_artist = {**lyric_video, "id": "12345678901", "title": "Different Band - Song"}
        with patch.object(app, "_youtube_json_rows", return_value=[lyric_video]) as lookup:
            choices = app._public_youtube_references([lyric_video, cover, other_artist], {"band"}, {"song"})
        lookup.assert_called_once_with([app._reference_url(lyric_video["id"])])
        self.assertEqual(choices, [{**lyric_video, "alternate_source": True}])

    def test_public_references_exclude_a_excerpt_when_full_upload_lengths_agree(self):
        records = [
            {"id": f"reference{i:02}", "title": "Band - Song", "channel": f"Uploader {i}",
             "duration": duration, "formats": [{"acodec": "opus"}]}
            for i, duration in enumerate((42, 188, 189, 193))
        ]
        with patch.object(app, "_youtube_json_rows", return_value=records):
            choices = app._public_youtube_references(records, {"band"}, {"song"})
        self.assertEqual([entry["duration"] for entry in choices], [188, 189, 193])

    def test_song_search_applies_lyrics_and_the_first_usable_reference(self):
        lrc = "[00:05.00] A lyric line"
        records = [{"artistName": "Band", "trackName": "Song", "duration": 200, "syncedLyrics": lrc}]
        blocked = {"id": "abcdefghijk", "title": "Song", "restriction": "YouTube Music Premium 제한"}
        alternative = {"id": "ABCDEFGHIJK", "title": "Song", "duration": 200, "alternate_source": True}
        with (
            patch.object(app, "_lyric_metadata_pairs", return_value=[]),
            patch.object(app, "search_lrclib_candidates", return_value=(records, "")),
            patch.object(app, "_youtube_search_reference", return_value=[blocked, alternative]),
        ):
            result = app.search_studio_song("Band", "Song")
        self.assertEqual(result[2], "A lyric line")
        self.assertEqual(result[10], lrc)
        self.assertEqual(result[14], app._reference_url(alternative["id"]))
        self.assertEqual(result[6]["value"], result[14])
        self.assertEqual(len(result[6]["choices"]), 2)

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

    def test_multi_window_lead_in_tolerates_noisy_quiet_intro_on_full_songs(self):
        rng = app.np.random.default_rng(23)
        feature_rate = 10
        song = app.np.eye(12, dtype=float)[:, rng.integers(0, 12, 120)].repeat(feature_rate, axis=1)
        lead_in = app.np.eye(12, dtype=float)[:, rng.integers(0, 12, 14)].repeat(feature_rate, axis=1)
        corrupted_performance = app.np.concatenate((lead_in, song), axis=1)
        # Corrupt the opening 14s of the song in the live performance to simulate quiet solo + room noise.
        corrupted_performance[:, 14 * feature_rate : 28 * feature_rate] = app.np.eye(12, dtype=float)[
            :, rng.integers(0, 12, 14)
        ].repeat(feature_rate, axis=1)
        self.assertAlmostEqual(
            app._detect_performance_lead_in(song, corrupted_performance, feature_rate, 40),
            14.0,
            delta=0.5,
        )

    def test_dtw_trims_both_lead_in_and_lead_out_and_preserves_video_timestamps(self):
        rng = app.np.random.default_rng(31)
        feature_rate = 10
        song = app.np.eye(12, dtype=float)[:, rng.integers(0, 12, 95)].repeat(feature_rate, axis=1)
        intro = app.np.eye(12, dtype=float)[:, rng.integers(0, 12, 15)].repeat(feature_rate, axis=1)
        outro = app.np.eye(12, dtype=float)[:, rng.integers(0, 12, 11)].repeat(feature_rate, axis=1)
        concert = app.np.concatenate((intro, song, outro), axis=1)
        detected_in = app._detect_performance_lead_in(song, concert, feature_rate, 40)
        self.assertAlmostEqual(detected_in, 15.0, delta=0.4)
        trimmed = concert[:, round(detected_in * feature_rate) :]
        detected_out = app._detect_performance_lead_out(song, trimmed, feature_rate, 30)
        self.assertAlmostEqual(detected_out, 11.0, delta=0.4)

    def test_hangul_jamo_phrase_matching_recovers_sung_assimilations_without_false_matches(self):
        sim_close, edge_close = app._lyric_phrase_match(
            app.normalize_for_lyric_match("하지만 겨우 피어난"),
            app.normalize_for_lyric_match("아침 안겨우 피어난"),
        )
        self.assertGreaterEqual(sim_close, 0.75)
        self.assertTrue(edge_close)

        sim_unrelated, _ = app._lyric_phrase_match(
            app.normalize_for_lyric_match("내가 뭘 어쩌겠어"),
            app.normalize_for_lyric_match("습기 가득한 이곳을"),
        )
        self.assertLess(sim_unrelated, 0.45)

    def test_split_lyric_blocks_strips_inline_zero_width_characters(self):
        blocks = app.split_lyric_blocks("볼 수가 없다는 걸\u200b\n\u2060다음 줄\ufeff", "Every non-empty line", "Line 1")
        self.assertEqual([b.text for b in blocks], ["볼 수가 없다는 걸", "다음 줄"])
        self.assertEqual([b.sync_text for b in blocks], ["볼 수가 없다는 걸", "다음 줄"])

    def test_release_topic_channel_is_accepted_only_with_matching_distributor_artist(self):
        art_track = {
            "id": "abcdefghijk",
            "title": "비냄새",
            "track": "비냄새",
            "artist": "극동아시아타이거즈",
            "channel": "Release - Topic",
            "channel_is_verified": False,
            "duration": 206,
            "description": "Provided to YouTube by Distributor\n\nAuto-generated by YouTube.",
        }
        artist_keys = app._reference_names("극동아시아타이거즈", channel=True)
        title_keys = app._reference_names("비냄새")
        self.assertTrue(app._is_official_reference(art_track, artist_keys, title_keys))
        wrong_artist = {**art_track, "artist": "Other Band"}
        self.assertFalse(app._is_official_reference(wrong_artist, artist_keys, title_keys))

    def test_draft_from_anchors_recovers_single_line_before_long_guitar_solo(self):
        blocks = [app.LyricBlock(text, text) for text in ("chorus line one", "chorus line two", "after solo verse")]
        anchors = {
            0: app.CaptionLine(76.7, 81.2, "chorus line one", 0.85, "chorus line one", "draft-transcript"),
            2: app.CaptionLine(112.1, 114.3, "after solo verse", 0.85, "after solo verse", "draft-transcript"),
        }
        vocal_regions = [(65.0, 88.6), (111.1, 140.0)]

        def compare(part, windows):
            self.assertLessEqual(windows[0][1], 90.5)
            return (
                [
                    app.CaptionLine(77.0, 82.5, part[0].text, 0.5),
                    app.CaptionLine(82.7, 87.4, part[1].text, 0.4),
                ],
                [{"issues": []}, {"issues": []}],
            )

        captions, reports = app._draft_from_anchors(blocks, anchors, 150.0, compare, vocal_regions=vocal_regions)
        self.assertEqual(reports[1]["issues"], [])
        self.assertAlmostEqual(captions[1].start, 82.7, delta=0.1)

    def test_muffled_live_vocals_use_vocal_regions_and_clean_gap_interpolation(self):
        baseline = [
            app.CaptionLine(52.3, 55.0, "line one", timing_source="music-consensus", lyric_index=1),
            app.CaptionLine(55.1, 57.2, "line two", timing_source="", lyric_index=2),
            app.CaptionLine(57.4, 59.6, "line three", timing_source="music-consensus", lyric_index=3),
            app.CaptionLine(61.8, 65.2, "muffled four", timing_source="music-consensus", lyric_index=4),
        ]
        checked = list(baseline)
        reports = [
            {"issues": [], "method": "audio-consensus"},
            {"issues": ["missing vocal evidence"]},
            {"issues": [], "method": "audio-consensus"},
            {
                "issues": ["low word evidence", "low opening word evidence"],
                "word_probability": 0.08,
                "wide": [61.90, 65.10],
                "narrow": [61.95, 65.20],
            },
        ]
        placed, unplaced, _ = app._export_cover_context(
            baseline, checked, reports, vocal_regions=[(51.5, 66.0)],
        )
        self.assertEqual([c.lyric_index for c in placed], [1, 2, 3, 4])
        self.assertEqual(unplaced, [])
        self.assertEqual(placed[1].timing_source, "interpolated")
        self.assertEqual(placed[1].review_reason, "")
        self.assertEqual(placed[3].timing_source, "vocal-region")

    def test_direct_untimed_cover_falls_back_to_partial_verified_export_instead_of_aborting(self):
        blocks = [app.LyricBlock(t, t) for t in ("first phrase", "second phrase", "third phrase", "fourth phrase")]
        partial_cues = [
            app.CaptionLine(10, 12, "first phrase", 0.8, "first phrase", "draft-transcript"),
            app.CaptionLine(13, 15, "second phrase", 0.8, "second phrase", "draft-transcript"),
            app.CaptionLine(16, 18, "third phrase", 0.8, "third phrase", "draft-transcript"),
            app.CaptionLine(0, 0, "fourth phrase", 0.0, "fourth phrase", ""),
        ]
        partial_diag = [
            {"issues": []},
            {"issues": []},
            {"issues": []},
            {"issues": ["invalid timing", "missing lyric context"]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            with patch.object(
                app,
                "_estimate_untimed_alignment",
                side_effect=[
                    (partial_cues, [{"issues": ["low word evidence"]}] * 4, "cpu"),
                    (partial_cues, partial_diag, "cpu"),
                ],
            ):
                captions, status = app.align_cover_from_untimed_lyrics(blocks, Path("vocals.wav"), job, 25.0, "small", "en")
            self.assertEqual([c.text for c in captions], ["first phrase", "second phrase", "third phrase"])
            self.assertIn("3/4줄", status)
            self.assertTrue((job / "unplaced_reference_lyrics.json").is_file())

    def test_untimed_cover_keeps_first_pass_anchors_after_sparse_recheck(self):
        lines = ("first verse", "follow the trail", "over the river", "sing it again", "sing it again")
        blocks = [app.LyricBlock(line, line) for line in lines]
        starts = [10, 13, 17, 43, 46]
        first = [app.CaptionLine(start, start + 2, line, sync_text=line) for line, start in zip(lines, starts)]
        last = [first[0], *[app.CaptionLine(0, 0, line) for line in lines[1:]]]
        primary = [{"issues": ["uncertain opening word"]}, *[{"issues": []} for _ in lines[1:]]]
        retry = [{"issues": []}, *[{"issues": ["invalid timing"]} for _ in lines[1:]]]
        placed, unplaced = app._merge_direct_cover_trials(blocks, first, primary, last, retry)
        self.assertEqual([(cue.lyric_index, cue.start) for cue in placed], [(1, 10), (2, 13), (3, 17)])
        self.assertEqual([row["lyric_index"] for row in unplaced], [4, 5])

    def test_untimed_cover_exports_low_evidence_lines_with_and_without_anchors(self):
        blocks = [app.LyricBlock(text, text) for text in ("first phrase", "middle phrase", "last phrase")]
        estimates = [app.CaptionLine(start, start + 1.6, block.text, 0.3, block.sync_text)
                     for start, block in zip((3.0, 6.0, 9.0), blocks)]
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory)
            for confirmed in (False, True):
                reports = [{"issues": [] if confirmed and i != 1 else ["low word evidence"]} for i in range(3)]
                with (
                    patch.object(app, "_estimate_untimed_alignment", return_value=(estimates, reports, "CPU")),
                    patch.object(app, "_separated_vocal_regions", return_value=[(3.0, 11.0)]),
                ):
                    result, status = app.align_cover_from_untimed_lyrics(
                        blocks, Path("vocals.wav"), job, 20.0, "small", "en", fill_unplaced=True,
                    )
                self.assertEqual([cue.lyric_index for cue in result], [1, 2, 3])
                self.assertEqual(result[1].timing_source, "interpolated")
                self.assertIn(f"예상 시각 {1 if confirmed else 3}줄", status)
                self.assertFalse((job / "unplaced_reference_lyrics.json").exists())
                if confirmed:
                    self.assertEqual([cue.start for cue in result], [3.0, 6.0, 9.0])

    def test_cover_sync_uses_japanese_in_multilingual_blocks_without_changing_display_text(self):
        text = "桜が咲く\n사쿠라가 사쿠\n벚꽃이 핀다\n\n雨が降る\n아메가 후루\n風が吹く\n바람이 분다"
        blocks = app.split_lyric_blocks(text, "Blank-line blocks", "All lines")
        originals = app._cover_sync_blocks(blocks, "auto", "All lines")
        self.assertEqual([block.text for block in originals], [block.text for block in blocks])
        self.assertEqual([block.sync_text for block in originals], ["桜が咲く", "雨が降る 風が吹く"])
        self.assertEqual(app.infer_lyric_language(originals, "auto"), "ja")
        selected = app.split_lyric_blocks(text, "Blank-line blocks", "Line 2")
        self.assertEqual(app._cover_sync_blocks(selected, "auto", "Line 2"), selected)

    def test_rechecks_long_sequential_estimates_and_only_moves_the_uncertain_run(self):
        cues = [app.CaptionLine(start, start + 1.5, str(index), timing_source=source, lyric_index=index)
                for index, (start, source) in enumerate([(10, "vocal"), (18, "interpolated"), (21, "interpolated"),
                                                         (24, "interpolated"), (33, "vocal")], 1)]

        def compare(first, stop, windows):
            self.assertEqual((first, stop), (1, 4))
            self.assertEqual(windows[0], (11.5, 33))
            return ([app.CaptionLine(0, 0, "2"), app.CaptionLine(24, 26, "3", 0.8), app.CaptionLine(28, 30, "4", 0.8)],
                    [{"issues": ["invalid timing"]}, {"issues": []}, {"issues": []}])

        refined, recovered = app._refine_estimated_cover_gaps(cues, 40, [(19, 33)], compare)
        self.assertEqual(recovered, 2)
        self.assertEqual([cue.start for cue in refined], [10, 20, 24, 28, 33])
        self.assertEqual([cue.timing_source for cue in refined],
                         ["vocal", "interpolated", "context-vocal", "context-vocal", "vocal"])
        self.assertTrue(refined[1].review_reason)

    def test_automatic_reference_reuses_aligned_audio_without_searching_youtube(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            previous = root / "previous" / "youtube_reference"
            previous.mkdir(parents=True)
            media = previous / "reference_download.webm"
            media.write_bytes(b"audio fixture")
            previous.joinpath("reference_download.info.json").write_text(
                json.dumps({"artist": "Artist", "track": "Song"}), encoding="utf-8",
            )
            prepare = root / "next"
            prepare.mkdir()
            with (
                patch.object(app, "DATA_ROOT", root),
                patch.object(app, "_is_official_reference", return_value=True),
                patch.object(app, "_youtube_search_reference") as search,
                patch.object(app, "extract_alignment_audio") as extract,
            ):
                app._remember_aligned_reference(previous.parent, "Artist", "Song")
                reference, status, artist, title = app.prepare_reference_audio(None, "", "Artist", "Song", prepare)
            search.assert_not_called()
            extract.assert_called_once()
            self.assertEqual((artist, title), ("Artist", "Song"))
            self.assertEqual(reference, prepare / "reference_22050.wav")
            self.assertIn("공식 원곡 재사용", status)
            self.assertEqual(prepare.joinpath("youtube_reference", media.name).read_bytes(), media.read_bytes())

    def test_artist_aliases_discovers_bilingual_youtube_artist(self):
        rows = [
            {"title": "윤하(YOUNHA) - 오르트구름", "channel": "Official", "uploader": "Official"},
            {"title": "Bounce - 조용필 (Bounce)", "channel": "Other", "uploader": "Other"},
        ]
        aliases = app._artist_aliases(rows, app._reference_names("윤하", channel=True), app._reference_names("오르트구름"))
        self.assertEqual(aliases.get("younha"), "YOUNHA")
        bounce_aliases = app._artist_aliases(rows, app._reference_names("조용필", channel=True), app._reference_names("Bounce"))
        self.assertNotIn("bounce", bounce_aliases)

    def test_youtube_search_rejects_unmatched_title_from_the_correct_artist(self):
        flat = [{"id": "vwstRC5Jl9w", "title": "Dried Flower", "channel": "優里 Official YouTube Channel", "channel_is_verified": True}]
        with (
            patch.object(app, "_youtube_json_rows", side_effect=[[], flat]),
            patch.object(app, "_lyric_metadata_pairs", return_value=[]),
        ):
            self.assertEqual(app._youtube_search_reference("優里", "アストロノーツ"), [])

    def test_rank_lrclib_candidates_rejects_unrelated_artist_without_expected_lines(self):
        records = [{
            "artistName": "Soundgarden",
            "trackName": "Flower",
            "duration": 206,
            "syncedLyrics": "[00:50.00] All of seventeen",
        }]
        self.assertEqual(app.rank_lrclib_candidates(records, "gongwon", "Flower", 208, None), [])

    def test_lyric_metadata_resolves_localized_names_by_catalog_track_id(self):
        rows = [{"title": "아스터(アスター) - 푸른 바람(青い風)", "channel": "배급 채널"}]
        storefronts = [
            {"results": [{"trackId": 10, "artistName": "アスター", "trackName": "青い風"}]},
            {"results": [
                {"trackId": 10, "artistName": "Aster", "trackName": "Blue Wind"},
                {"trackId": 11, "artistName": "Aster", "trackName": "Another Song"},
            ]},
        ]
        responses = [io.BytesIO(json.dumps(payload).encode()) for payload in storefronts]
        with (
            patch.object(app, "_youtube_json_rows", return_value=rows),
            patch.object(app.urllib.request, "urlopen", side_effect=responses),
        ):
            self.assertEqual(app._lyric_metadata_pairs("아스터", "푸른 바람"),
                             [("アスター", "青い風"), ("Aster", "Blue Wind")])

    def test_lyric_metadata_does_not_infer_a_title_from_one_verified_upload(self):
        rows = [{"title": "Popular Song", "channel": "아스터", "channel_is_verified": True}]
        with (
            patch.object(app, "_youtube_json_rows", return_value=rows),
            patch.object(app, "_catalog_track_names", return_value=[]) as catalog,
        ):
            self.assertEqual(app._lyric_metadata_pairs("아스터", "없는 노래"), [])
        catalog.assert_called_once_with(["아스터"], "없는 노래")

    def test_studio_lyric_preview_hides_timestamps_without_changing_applied_lrc(self):
        lrc = "[00:01.20][00:21.20]첫 줄\n[00:04.50]<00:04.55>둘째 줄\n그다음 줄"
        records = [{"artistName": "아스터", "trackName": "푸른 바람", "duration": 200, "syncedLyrics": lrc}]
        with (
            patch.object(app, "_lyric_metadata_pairs", return_value=[]),
            patch.object(app, "search_lrclib_candidates", return_value=(records, "")),
        ):
            state, _, preview, _, _ = app.search_studio_lyrics("아스터", "푸른 바람")
        self.assertEqual(preview, "첫 줄\n둘째 줄\n그다음 줄")
        self.assertEqual(app.preview_studio_lyrics(state, "0")[0], preview)
        self.assertEqual(app.apply_studio_lyrics(state, "0", "아스터", "푸른 바람")[0], lrc)
        self.assertEqual(app._studio_lyric_preview({"text": "[07:00] 약속", "timed": False}), "[07:00] 약속")

    def test_draft_audio_consensus_recovers_interior_chorus_when_demucs_gates_vocals(self):
        studio = [app.CaptionLine(t, t + 3, f"L{i}", 0.9, timing_source="lrclib", lyric_index=i)
                  for i, t in enumerate((10, 20, 30, 40), 1)]
        baseline = [app.replace(cue, start=cue.start + 10, end=cue.end + 10) for cue in studio]
        x = app.np.arange(60, dtype=float)
        first = x + 10
        second = first + 0.1
        reports = [
            {"issues": []},
            {"issues": ["missing"]},
            {"issues": []},
            {"issues": ["missing"]},
        ]
        checked, out_reports = app._draft_audio_consensus(
            studio, baseline, baseline, reports, x, first, second,
            vocal_regions=[(20, 23), (40, 43)], require_live_vocals=True,
        )
        self.assertEqual(out_reports[1]["issues"], [])
        self.assertEqual(out_reports[1]["method"], "audio-consensus")
        self.assertEqual(out_reports[3]["issues"], ["missing"])

    def test_fill_unplaced_cover_captions_interpolates_missing_lines_cleanly(self):
        baseline = [
            app.CaptionLine(10, 13, "line 1", lyric_index=1, timing_source="draft-transcript"),
            app.CaptionLine(13, 16, "line 2", lyric_index=2),
            app.CaptionLine(32, 35, "line 3", lyric_index=3, timing_source="draft-transcript"),
            app.CaptionLine(35, 38, "line 4", lyric_index=4),
        ]
        placed = [
            app.CaptionLine(10, 13, "line 1", lyric_index=1, timing_source="catalog-vocal"),
            app.CaptionLine(32, 35, "line 3", lyric_index=3, timing_source="catalog-vocal"),
        ]
        filled = app._fill_unplaced_cover_captions(baseline, placed, 45.0, vocal_regions=[(28, 32)])
        self.assertEqual([c.lyric_index for c in filled], [1, 2, 3, 4])
        self.assertGreaterEqual(filled[1].start, 28.0)
        self.assertLessEqual(filled[1].end, 32.0)
        self.assertLessEqual(filled[3].end, 45.0)

    def test_draft_from_anchors_recovers_last_line_on_separated_final_vocal_island(self):
        blocks = [app.LyricBlock(f"line {i}", f"line {i}") for i in range(3)]
        anchors = {0: app.CaptionLine(10.0, 13.0, "line 0", 0.9, "line 0", "draft-transcript")}
        regions = [(10.0, 20.0), (42.0, 46.0)]

        def compare(part, windows):
            if len(part) == 1 and part[0].text == "line 2" and windows[1][0] >= 40.0:
                return (
                    [app.CaptionLine(42.5, 45.5, "line 2", 0.65, "line 2")],
                    [{"wide": [42.5, 45.5], "narrow": [42.5, 45.5], "word_probability": 0.56, "issues": ["uncertain opening word"]}],
                )
            return (
                [app.CaptionLine(windows[1][0], windows[1][0] + 1.0, b.text, 0.01, b.text) for b in part],
                [{"issues": ["gap inside line"]} for _ in part],
            )

        cues, _ = app._draft_from_anchors(blocks, anchors, 50.0, compare, vocal_regions=regions)
        self.assertEqual(cues[2].timing_source, "draft-region")
        self.assertAlmostEqual(cues[2].start, 42.5)
        self.assertAlmostEqual(cues[2].end, 45.5)

    def test_draft_from_anchors_recovers_line_after_anchor_and_span_tail(self):
        blocks = [app.LyricBlock(f"line {i}", f"line {i}") for i in range(4)]
        anchors = {
            0: app.CaptionLine(10.0, 13.0, "line 0", 0.9, "line 0", "draft-transcript"),
            3: app.CaptionLine(50.0, 53.0, "line 3", 0.9, "line 3", "draft-transcript"),
        }
        regions = [(10.0, 38.0), (48.0, 54.0)]

        def compare(part, windows):
            if len(part) == 2 and part[0].text == "line 0" and windows[1][1] <= 20.0:
                return (
                    [app.CaptionLine(10.0, 13.0, "line 0", 0.9, "line 0"),
                     app.CaptionLine(13.5, 16.5, "line 1", 0.8, "line 1")],
                    [{"issues": []}, {"issues": []}],
                )
            if len(part) == 1 and part[0].text == "line 2" and windows[1][0] >= 30.0:
                return (
                    [app.CaptionLine(33.5, 37.5, "line 2", 0.48, "line 2")],
                    [{"wide": [33.5, 37.5], "narrow": [33.5, 37.5], "word_probability": 0.48, "issues": ["uncertain opening word"]}],
                )
            return (
                [app.CaptionLine(windows[1][0], windows[1][0] + 1.0, b.text, 0.01, b.text) for b in part],
                [{"issues": ["gap inside line"]} for _ in part],
            )

        cues, _ = app._draft_from_anchors(blocks, anchors, 55.0, compare, vocal_regions=regions)
        self.assertAlmostEqual(cues[1].start, 13.5)
        self.assertAlmostEqual(cues[2].start, 33.5)

    def test_fill_unplaced_snaps_to_interior_vocal_island_in_long_gap(self):
        baseline = [
            app.CaptionLine(170.0, 171.0, "line 28", lyric_index=28, timing_source="draft-transcript"),
            app.CaptionLine(171.0, 175.0, "line 29", lyric_index=29),
            app.CaptionLine(213.6, 217.2, "line 30", lyric_index=30, timing_source="draft-region"),
        ]
        placed = [
            app.CaptionLine(168.0, 170.96, "line 28", lyric_index=28, timing_source="music-consensus"),
            app.CaptionLine(213.6, 217.2, "line 30", lyric_index=30, timing_source="music-consensus"),
        ]
        regions = [(123.7, 183.7), (185.9, 188.2), (191.7, 194.1), (196.5, 217.0)]
        filled = app._fill_unplaced_cover_captions(baseline, placed, 232.0, vocal_regions=regions)
        self.assertAlmostEqual(filled[1].start, 191.7)
        self.assertAlmostEqual(filled[1].end, 194.1)

    def test_locate_song_in_long_video_handles_transposition(self):
        rng = app.np.random.default_rng(42)
        rate = 50
        ref = app.np.repeat((rng.random((12, 20)) ** 4).astype(app.np.float32), 2 * rate, axis=1)
        perf = app.np.repeat((rng.random((12, 90)) ** 4).astype(app.np.float32), 2 * rate, axis=1)
        target_start = 75 * rate
        perf[:, target_start : target_start + ref.shape[1]] = app.np.roll(ref, 3, axis=0)
        located = app._locate_song_in_long_video(ref, perf, rate)
        self.assertIsNotNone(located)
        self.assertLessEqual(located[0], 75.0)
        self.assertGreaterEqual(located[1], 115.0)

    def test_fetch_youtube_subtitle_lyrics_parses_vtt_cleanly(self):
        vtt = (
            "WEBVTT\n\n"
            "00:00:01.000 --> 00:00:03.000\n[Music]\n\n"
            "00:00:03.000 --> 00:00:06.000\n첫 번째 가사\n\n"
            "00:00:06.000 --> 00:00:09.000\n첫 번째 가사\n\n"
            "00:00:09.000 --> 00:00:12.000\n<i>두 번째 가사</i>\n\n"
            "00:00:12.000 --> 00:00:15.000\n세 번째 가사\n\n"
            "00:00:15.000 --> 00:00:18.000\n네 번째 가사\n\n"
            "00:00:18.000 --> 00:00:21.000\n다섯 번째 가사\n\n"
            "00:00:21.000 --> 00:00:24.000\n여섯 번째 가사\n"
        )

        def fake_run(cmd):
            tmpl = cmd[cmd.index("-o") + 1]
            Path(tmpl.replace("%(ext)s", "ko.vtt")).write_text(vtt, encoding="utf-8")

        with patch.object(app, "run", side_effect=fake_run):
            res = app._fetch_youtube_subtitle_lyrics("https://www.youtube.com/watch?v=test123")
        self.assertIsNotNone(res)
        text, src = res
        self.assertEqual(src, "YouTube 자막")
        self.assertEqual(text.splitlines()[0], "첫 번째 가사")
        self.assertEqual(text.splitlines()[1], "두 번째 가사")
        self.assertEqual(len(text.splitlines()), 6)

    def test_apply_subtitle_preroll_avoids_overlap(self):
        cues = [
            app.CaptionLine(10.0, 12.0, "line 1", lyric_index=1),
            app.CaptionLine(12.05, 14.0, "line 2", lyric_index=2),
        ]
        shifted = app.apply_subtitle_preroll(cues, 0.20)
        self.assertAlmostEqual(shifted[0].start, 9.80)
        self.assertAlmostEqual(shifted[1].start, 11.85)
        self.assertAlmostEqual(shifted[0].end, shifted[1].start)
        self.assertEqual(shifted[1].end, cues[1].end)

    def test_populate_batch_rows_and_build_app_clean(self):
        rows = app._populate_batch_rows(["C:/videos/공원 - 곰팡이.mp4", "C:/videos/무희.mp4"])
        self.assertEqual(rows, [
            [str(Path("C:/videos/공원 - 곰팡이.mp4")), "공원", "곰팡이", "auto"],
            [str(Path("C:/videos/무희.mp4")), "", "무희", "auto"],
        ])
        demo = app.build_app()
        self.assertIsNotNone(demo)
        config = demo.get_config_file()
        component_labels = {component["id"]: component["props"].get("label") for component in config["components"]}
        lookup = next(event for event in config["dependencies"] if event["api_name"] == "lookup_lrclib_metadata")
        self.assertEqual([component_labels[output] for output in lookup["outputs"]], ["곡 정보 검색 결과"])
        table_edit = next(event for event in config["dependencies"] if event["api_name"] == "_batch_edit_table")
        batch_table = next(component["props"] for component in config["components"] if component["id"] == table_edit["inputs"][0])
        self.assertTrue(batch_table["interactive"])
        self.assertEqual(batch_table["static_columns"], [0, 4, 5, 6])

    def test_write_ass_blur_gap_fade_and_multi_font_overlay(self):
        with tempfile.TemporaryDirectory() as tmp:
            ass_path = Path(tmp) / "styled.ass"
            cues = [
                app.CaptionLine(2.0, 4.0, "첫 줄"),
                app.CaptionLine(4.2, 6.0, "둘째 줄"),
                app.CaptionLine(9.0, 12.0, "간주 후 줄"),
            ]
            overlay = app._build_overlay_config(
                True, 50.0, 14.0, 10.0, "#FFFFFF", "#000000", 2.0, 2.0, 4.0, 0.0, 400,
                "안단테 가을공연", "Malgun Gothic", 42,
                "{song_title}", "Batang", 84,
                "{artist}", "Gulim", 46,
            )
            resolved = app._resolve_overlay_config(overlay, artist="이준형", song_title="꽃밭")
            app.write_ass(
                cues, ass_path, title="꽃밭", font="Malgun Gothic", font_size=48,
                position="Bottom center", primary_color="#FFFFFF", outline_color="#000000",
                outline=2.5, shadow=3.0, margin_v=70, shadow_blur=4.0, fade_ms=350, fade_gap=1.0,
                overlay_config=resolved, video_duration=180.0,
            )
            content = ass_path.read_text(encoding="utf-8-sig")
            self.assertIn(r"{\blur4}{\fad(350,0)}첫 줄", content)
            self.assertIn(r"{\blur4}{\fad(0,350)}둘째 줄", content)
            self.assertIn(r"{\blur4}{\fad(350,350)}간주 후 줄", content)
            self.assertIn("Style: Overlay,", content)
            self.assertIn(r"\fnBatang\fs84}{\blur4}{\fad(400,400)}꽃밭", content)
            self.assertIn(r"\fnGulim\fs46}{\blur4}{\fad(400,400)}이준형", content)
            self.assertIn("0:03:00.00,Overlay", content)

    def test_japanese_subtitle_font_preserves_translation_and_latin_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            ass_path = Path(tmp) / "mixed.ass"
            cues = [
                app.CaptionLine(1, 3, "桜が咲く Spring\n봄이 오네"),
                app.CaptionLine(4, 6, "余韻"),
                app.CaptionLine(7, 9, "한국어(漢字)"),
            ]
            overlay = {"enabled": True, "lines": [{"text": "밤 桜が咲く Live", "font": "Batang"}]}
            app.write_ass(cues, ass_path, "Test", "NanumBarunGothicOTF", 48, "Bottom center",
                          "#FFFFFF", "#000000", 2, 1, 70, overlay_config=overlay)
            content = ass_path.read_text(encoding="utf-8-sig")
            self.assertIn("Style: Default,NanumBarunGothicOTF,", content)
            self.assertIn(r"{\fnPretendard JP}桜が咲く{\fn} Spring\N봄이 오네", content)
            self.assertIn(r"{\fnPretendard JP}余韻{\fn}", content)
            self.assertIn(",,한국어(漢字)", content)
            self.assertIn(r"밤 {\fnPretendard JP}桜が咲く{\fnBatang} Live", content)

        self.assertEqual(app._ass_subtitle_text("余韻", japanese_context=False), "余韻")

    def test_preview_renders_the_first_lyric_block_and_title_with_the_ass_filter(self):
        from PIL import Image

        rendered_ass = []

        def render_frame(command):
            output = Path(command[-1])
            subtitles = output.with_suffix(".ass")
            self.assertIn(app._subtitle_filter(subtitles), command)
            rendered_ass.append(subtitles.read_text(encoding="utf-8-sig"))
            Image.new("RGB", (16, 9)).save(output)

        overlay = [
            True, 50, 14, 10, "#FFFFFF", "#000000", 2, 2, 4, 2, 900,
            "{song_title}", "Batang", 80, "", "", 30, "", "", 30, "Drop shadow", "#000000",
        ]
        with patch.object(app, "run", side_effect=render_frame):
            result = app.subtitle_style_preview(
                None, "[ar:아티스트]\n[00:02.00] 桜が咲く\n벚꽃이 핀다\n[00:04.00] 둘째 줄",
                "Blank-line blocks", "Line 1", "Bahnschrift", 48, "Custom", 70,
                "#FFFFFF", "#000000", 2.5, 4, 25, 65, "7", 5, "Soft halo", "#000000",
                "아티스트", "테스트 곡", "ja", *overlay,
            )
        self.assertEqual(result.size, (16, 9))
        ass = rendered_ass[0]
        self.assertIn("Style: Default,Bahnschrift,48,", ass)
        self.assertIn(r"{\pos(480.00,702.00)}{\blur5}", ass)
        self.assertIn(r"{\fnPretendard JP}桜が咲く{\fn}\N벚꽃이 핀다", ass)
        self.assertIn(r"\fnBatang\fs80}", ass)
        self.assertIn("테스트 곡", ass)
        self.assertNotIn("둘째 줄", ass)
        self.assertNotIn(r"\fad", ass)

    def test_batch_per_video_override(self):
        rows = [["C:/v/a.mp4", "이준형", "꽃밭(수정)", "한국어"]]
        table, overrides, box_upd, *_ = app._batch_save_override(
            0, rows, {}, "커스텀 가사",
            True, True, "공연", "Malgun Gothic", 40, "{song_title}", "Batang", 80, "{artist}", "Gulim", 44,
        )
        self.assertEqual(table[0][2], "꽃밭(수정)")
        self.assertEqual(table[0][3], "ko")
        self.assertEqual(overrides["C:/v/a.mp4"]["lyrics"], "커스텀 가사")
        self.assertTrue(overrides["C:/v/a.mp4"]["ov_custom"])
        self.assertTrue(box_upd["visible"])

    def test_batch_inline_song_edit_clears_old_search_choices_before_saving(self):
        path = "C:/v/a.mp4"
        url = "https://www.youtube.com/watch?v=12345678901"
        overrides = {path: {"source_query": ("밴드", "이전 곡"), "source_status": "검색 완료",
                            "lyrics": "이전 가사", "lyric_candidates": [{"text": "이전 가사", "label": "이전 후보"}],
                            "reference_url": url, "reference_candidates": [("원곡 후보", url)]}}
        edited = [[path, "밴드", "다른 곡 ", "영어", "이전 후보", "원곡 후보", "실패"]]
        table, lyrics, reference, *_ = app._batch_edit_table(edited, overrides, {path: {"status": "실패"}}, 0)
        self.assertEqual(table[0][1:], ["밴드", "다른 곡", "en", "미검색 · 자동 시도", "미검색 · 자동 시도", "실패"])
        self.assertEqual((lyrics, reference), ("", ""))
        saved, sources, *_ = app._batch_save_override(
            0, table, overrides, "이전 가사", False, True, "", "Arial", 42,
            "{song_title}", "Arial", 84, "{artist}", "Arial", 46, url,
        )
        self.assertEqual(saved[0][2], "다른 곡")
        self.assertFalse(sources[path].get("lyrics"))
        self.assertFalse(sources[path].get("reference_url"))

    def test_shadow_styles_ass(self):
        cues = [app.CaptionLine(1.0, 3.0, "테스트")]
        with tempfile.TemporaryDirectory() as tmp:
            for key, marker in (
                ("Soft halo", r"{\blur4}"),
                ("Hard 3D", r"{\blur0}"),
                ("Neon glow", "&H00FF0080"),
                ("Long diagonal", r"\xshad"),
                ("Backdrop box", ",3,"),
            ):
                p = Path(tmp) / f"{key.replace(' ', '_')}.ass"
                app.write_ass(
                    cues, p, title="t", font="Malgun Gothic", font_size=48,
                    position="Bottom center", primary_color="#FFFFFF", outline_color="#000000",
                    outline=2.0, shadow=3.0, margin_v=70, shadow_style=key, shadow_color="#8000FF",
                )
                self.assertIn(marker, p.read_text(encoding="utf-8-sig"))

    def test_auto_fetched_plain_lyrics_splits_lines_even_under_blank_line_grouping(self):
        plain = "첫 번째 줄 가사입니다\n두 번째 줄 가사입니다\n세 번째 줄 가사입니다\n네 번째 줄 가사입니다"
        seen_blocks = []

        def fake_align(blocks, *args, **kwargs):
            seen_blocks.extend(blocks)
            cues = [
                app.CaptionLine(10.0 + i * 4.0, 13.0 + i * 4.0, b.text, 0.9, timing_source="draft-transcript", lyric_index=i + 1)
                for i, b in enumerate(blocks)
            ]
            return cues, "ok"

        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            with (
                patch.object(app, "prepare_reference_audio", side_effect=app.OfficialReferenceNotFound("skip")),
                patch.object(app, "fetch_lrclib_synced_lyrics", return_value=("", "no lrclib")),
                patch.object(app, "_fetch_auto_plain_lyrics", return_value=(
                    plain, "Melon 가사", "극동아시아타이거즈", "비냄새",
                )),
                patch.object(app, "_cover_vocal_audio", return_value=job / "vocal.wav"),
                patch.object(app, "align_cover_from_untimed_lyrics", side_effect=fake_align),
            ):
                captions, note = app.make_cover_captions(
                    job / "video.mp4", None, "", "극동아시아타이거즈", "비냄새", "",
                    "Blank-line blocks", "Line 1", True, "medium", "auto", False, 180.0, job,
                )
        self.assertEqual(len(seen_blocks), 4)
        self.assertEqual([b.sync_text for b in seen_blocks], plain.splitlines())
        self.assertEqual(len(captions), 4)
        self.assertIn("Melon 가사", note)

    def test_skipped_or_failed_trim_still_burns_at_original_times(self):
        for song_start in (2.0, 6.0):
            with self.subTest(song_start=song_start), tempfile.TemporaryDirectory() as tmp:
                job = Path(tmp)
                video = job / "input.mp4"
                with (
                    patch.object(app, "ffprobe_duration", return_value=20.0),
                    patch.object(app, "make_job_dir", return_value=job),
                    patch.object(app, "_performance_song_start", return_value=song_start),
                    patch.object(app, "_trim_video", side_effect=RuntimeError("encoder unavailable")) as trim,
                    patch.object(app, "subtitle_frame_aspect", return_value=16 / 9),
                    patch.object(app, "burn_subtitles", return_value="test") as burn,
                ):
                    ass, srt, mp4, note, _ = app.create_subtitles(
                        str(video), None, "", "Artist", "Song", "[00:08.00] First line",
                        "Every non-empty line", "All lines", "Even spacing", 0, "",
                        False, False, "Piecewise anchors", "Malgun Gothic", 48, "Bottom center",
                        70, "#FFFFFF", "#000000", 2, 1, "medium", "en", False, True,
                        trim_song=True,
                    )
                self.assertTrue(mp4, note)
                self.assertEqual(trim.called, song_start > 3)
                burn.assert_called_once_with(video, Path(ass), Path(mp4))
                self.assertIn("00:00:08,000", Path(srt).read_text(encoding="utf-8"))
                self.assertIn("곡 앞뒤 자르기 생략", note)

    def test_song_trim_keeps_three_seconds_before_and_the_original_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            video = job / "input.mp4"
            with (
                patch.object(app, "ffprobe_duration", return_value=30.0),
                patch.object(app, "make_job_dir", return_value=job),
                patch.object(app, "_performance_song_start", return_value=8.0),
                patch.object(app, "_trim_video") as trim,
                patch.object(app, "subtitle_frame_aspect", return_value=16 / 9),
            ):
                _, srt, _, note, _ = app.create_subtitles(
                    str(video), None, "", "Artist", "Song", "[00:09.00] First line",
                    "Every non-empty line", "All lines", "Even spacing", 0, "",
                    False, False, "Piecewise anchors", "Malgun Gothic", 48, "Bottom center",
                    70, "#FFFFFF", "#000000", 2, 1, "medium", "en", False, False,
                    trim_song=True,
                )
            self.assertTrue(srt, note)
            trim.assert_called_once_with(video, job / "Artist_Song_trimmed.mp4", 5.0, 30.0)
            metadata = json.loads((job / "alignment.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["duration"], 25.0)
            self.assertEqual(metadata["song_start"], 3.0)
            self.assertEqual(metadata["title_start"], 0.0)
            self.assertIn("00:00:04,000", Path(srt).read_text(encoding="utf-8"))

    def test_reference_entry_uses_earliest_audible_part_in_the_full_mix(self):
        import numpy as np

        rate = 8000
        for first_part, second_part in ((0.6, 1.4), (1.4, 0.6), (0, 1.4)):
            with self.subTest(first_part=first_part, second_part=second_part):
                t = np.arange(2 * rate) / rate
                mix = 0.08 * np.sin(2 * np.pi * 220 * t) * (t >= first_part)
                mix += 0.08 * np.sin(2 * np.pi * 440 * t) * (t >= second_part)
                self.assertAlmostEqual(app._first_audio_entry(mix, rate), min(first_part, second_part), places=2)

    def test_opening_pickup_in_the_mix_can_precede_the_reference_cue(self):
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory)
            diagnostics = job / "dtw" / "alignment_candidates.json"
            diagnostics.parent.mkdir()
            diagnostics.write_text(json.dumps({
                "performance_lead_in_seconds": 12,
                "performance_song_start_seconds": 13,
                "performance_lead_out_seconds": 8,
            }), encoding="utf-8")
            with patch.object(app, "_quiet_video_start", return_value=10):
                self.assertEqual(app._performance_song_start(Path("clip.mp4"), job, 30), 10)
            with patch.object(app, "_quiet_video_start", return_value=2):
                self.assertEqual(app._performance_song_start(Path("clip.mp4"), job, 30), 13)

    def test_sustained_music_entry_after_noise_reuses_an_earlier_pickup(self):
        backing = app.np.r_[app.np.full(250, -48), app.np.full(350, -18)]
        backing[90:106] = -16  # A crowd bump is too brief to be a song start.
        mix = backing.copy()
        mix[230:250] = -28
        with patch.object(app, "_wav_frame_levels", side_effect=[backing, mix]):
            self.assertAlmostEqual(app._sustained_music_entry(Path("backing.wav"), Path("mix.wav")), 23, delta=0.3)
        with patch.object(app, "_wav_frame_levels", return_value=app.np.full(600, -18)):
            self.assertEqual(app._sustained_music_entry(Path("already-playing.wav")), 0)

    @unittest.skipUnless(app.os.name == "nt", "Windows native folder picker")
    def test_output_picker_returns_the_native_selection_and_keeps_the_path_on_cancel(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "공연 결과"
            folder.mkdir()
            with patch.object(app, "_windows_folder_dialog", return_value=str(folder)) as pick:
                self.assertEqual(app._browse_output_folder(str(folder / "미생성")), str(folder))
            pick.assert_called_once_with(folder.resolve())
            with patch.object(app, "_windows_folder_dialog", return_value=""):
                self.assertEqual(app._browse_output_folder(str(folder)), app.gr.skip())

    def test_melon_recovers_unambiguous_long_cover_title_with_a_misplaced_word(self):
        entered = "저물어가는 하늘 아래 너 우리가 걸어가던"
        original = "저물어가는 하늘 아래 우리가 걸어가던 길"
        lyrics = "line one\nline two\nline three\nline four"
        search_hit = "goSongDetail('55201')"
        details = (
            f'<div class="song_name"><strong>곡명</strong>{original}</div>'
            '<div class="artist">Original artist</div>'
            f'<div class="lyric" id="d_video_summary">{lyrics.replace(chr(10), "<br>")}</div>'
        )
        responses = []

        def fake_open(request, **kwargs):
            url = app.urllib.parse.unquote(request.full_url)
            responses.append(url)
            text = details if url.endswith("songId=55201") else (
                search_hit if url.endswith("q=저물어가는 하늘 아래 우리가 걸어가던") else ""
            )
            return io.BytesIO(text.encode())

        with patch.object(app.urllib.request, "urlopen", side_effect=fake_open):
            self.assertEqual(app._search_melon_lyrics([("Cover artist", entered)], allow_cover=True),
                             (lyrics, "Original artist", original))
        self.assertTrue(any(url.endswith("songId=55201") for url in responses))

    def test_reapply_subtitle_style(self):
        captions_data = [
            {"start": 10.0, "end": 12.0, "text": "첫 줄", "lyric_index": 1},
            {"start": 12.2, "end": 14.0, "text": "둘째 줄", "lyric_index": 2},
            {"start": None, "end": None, "text": "미배치", "lyric_index": 3},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ass_path = root / "song.ass"
            mp4_path = root / "song_subtitled.mp4"
            vid_path = root / "video.mp4"
            vid_path.write_bytes(b"fake")
            last_job = {
                "job_dir": str(root),
                "video_path": str(vid_path),
                "ass_path": str(ass_path),
                "mp4_path": str(mp4_path),
                "artist": "공원",
                "song_title": "곰팡이",
                "duration": 180.0,
                "frame_aspect": 16 / 9,
            }
            ov_args = (
                True, 50.0, 20.0, 10.0, "#FFFFFF", "#000000", 2.0, 2.0, 4.0, 0.0, 400,
                "공연", "Malgun Gothic", 40, "{song_title}", "Malgun Gothic", 72, "{artist}", "Malgun Gothic", 42,
                "Drop shadow", "#000000",
            )
            ass_upd, mp4_upd, prev_upd, status_txt, re_upd = app.reapply_subtitle_style(
                last_job, captions_data, "Malgun Gothic", 56, "Custom", 70,
                "#FFFF00", "#000000", 3.0, 2.0, 50.0, 82.0, "2", 4.0, 300, 1.0,
                "Soft halo", "#112233", False, *ov_args,
            )
            self.assertEqual(ass_upd["value"], str(ass_path))
            self.assertIn("ASS 파일 업데이트됨", status_txt)
            self.assertTrue(re_upd["visible"])
            ass_text = ass_path.read_text(encoding="utf-8-sig")
            self.assertIn(r"\pos(960.00,885.60)", ass_text)
            self.assertIn("곰팡이", ass_text)
            self.assertIn("첫 줄", ass_text)

            with patch.object(app, "burn_subtitles", return_value="QSV") as mock_burn:
                _, mp4_upd2, prev_upd2, status2, _ = app.reapply_subtitle_style(
                    last_job, captions_data, "Malgun Gothic", 56, "Bottom center", 70,
                    "#FFFFFF", "#000000", 2.5, 2.0, 50.0, 90.0, "2", 4.0, 300, 1.0,
                    "Drop shadow", "#000000", True, *ov_args,
                )
            mock_burn.assert_called_once_with(vid_path, ass_path, mp4_path)
            self.assertEqual(mp4_upd2["value"], str(mp4_path))
            self.assertEqual(prev_upd2, str(mp4_path))
            self.assertIn("QSV", status2)

    def test_stop_batch_cancels_only_the_calling_session(self):
        first, second = Event(), Event()
        with (
            patch.dict(app._active_batch_jobs, {"first": first, "second": second}, clear=True),
            patch.object(app.gr, "Info"),
        ):
            app.stop_batch_job(SimpleNamespace(session_hash="unknown"))
        self.assertFalse(first.is_set())
        self.assertFalse(second.is_set())
        with (
            patch.dict(app._active_batch_jobs, {"first": first, "second": second}, clear=True),
            patch.object(app.gr, "Info"),
        ):
            app.stop_batch_job(SimpleNamespace(session_hash="second"))
        self.assertFalse(first.is_set())
        self.assertTrue(second.is_set())

    def test_burn_subtitles_retries_with_aac_when_cpu_audio_copy_fails(self):
        with (
            patch.object(app, "ffmpeg_has_encoder", return_value=False),
            patch.object(app, "run", side_effect=[RuntimeError("Could not write header"), None]) as runner,
        ):
            encoder = app.burn_subtitles(Path("input.mov"), Path("subtitle.ass"), Path("output.mp4"))

        self.assertEqual(encoder, "libx264 CPU fallback (AAC audio)")
        self.assertIn("copy", runner.call_args_list[0].args[0])
        self.assertIn("aac", runner.call_args_list[1].args[0])

    def test_run_subtitle_worker_includes_log_tail_on_failure(self):
        class FailingProcess:
            pid = 12345
            returncode = 1

            def poll(self):
                return 1

            def kill(self):
                pass

            def wait(self):
                return 1

        def fake_popen(*_args, **kwargs):
            kwargs["stdout"].write(b"RuntimeError: boom details\n")
            kwargs["stdout"].flush()
            return FailingProcess()

        with patch.object(app.subprocess, "Popen", side_effect=fake_popen):
            with self.assertRaisesRegex(RuntimeError, "boom details"):
                app._run_subtitle_worker((), Event())


if __name__ == "__main__":
    unittest.main()
