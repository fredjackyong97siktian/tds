from contextlib import ExitStack
from datetime import datetime, timedelta
import hashlib
import json
import unittest
from unittest.mock import Mock, patch

from pydantic import ValidationError

from app.services import grouping_sliding as pipeline, grouping_comparisons as compare
from app.services.grouping_matching_settings import MatchingSettings
from app.services import grouping_matching_settings, grouping_rerun, grouping_estimate, workflow_service as workflow


BASE = datetime(2026, 12, 9, 10)


def trigger(i, minute=None, identity=False, frames=6):
    return {"trigger_id": i, "trigger_time": BASE + timedelta(minutes=i if minute is None else minute),
            "phone_entry_id": i if identity else None, "credit_card_entry_id": None,
            "frames": [{"index": n + 1, "image_url": f"https://example.test/{i}/{n}.jpg", "status": "ok"} for n in range(frames)]}


def answer(choice, options, probability=.95):
    return {"type": "choice", "choice": choice, "confidence": .9,
            "probabilities": {key: probability if key == choice else (1 - probability) / (len(options) - 1) for key in options}}


class PlanningTests(unittest.TestCase):
    def test_sliding_overlap_and_exact_pair_counts(self):
        rows = [trigger(i) for i in range(1, 15)]
        windows = list(pipeline.sliding_windows(rows, MatchingSettings()))
        self.assertEqual([[r["trigger_id"] for r in w] for w in windows], [list(range(1, 7)), list(range(5, 11)), list(range(9, 15))])
        self.assertEqual(len(list(__import__('itertools').combinations(windows[0], 2))), 15)

    def test_time_boundary_reduces_batch_and_advances_overlap(self):
        rows = [trigger(i + 1, minute) for i, minute in enumerate([0, 5, 12, 18, 27, 32, 48, 49])]
        windows = list(pipeline.sliding_windows(rows, MatchingSettings()))
        self.assertEqual([r["trigger_id"] for r in windows[0]], [1, 2, 3, 4, 5])
        self.assertEqual(windows[1][0]["trigger_id"], 4)
        self.assertTrue(all((compare.stamp(w[-1]) - compare.stamp(w[0])).total_seconds() <= 1800 for w in windows))

    def test_sparse_singletons_never_loop(self):
        windows = list(pipeline.sliding_windows([trigger(i, i * 60) for i in range(20)], MatchingSettings()))
        self.assertEqual(len(windows), 20)

    def test_zero_overlap_and_image_budget_are_supported(self):
        rows = [trigger(i) for i in range(10)]
        windows = list(pipeline.sliding_windows(rows, MatchingSettings(overlap=0, max_images=18)))
        self.assertEqual([len(w) for w in windows], [3, 3, 3, 1])
        with self.assertRaises(ValueError):
            list(pipeline.sliding_windows([trigger(1, frames=37)], MatchingSettings()))

    def test_visit_boundary_and_period_end(self):
        settings = MatchingSettings()
        self.assertTrue(pipeline.valid_pair(trigger(1, 0), trigger(2, 30), settings, BASE + timedelta(hours=1)))
        self.assertFalse(pipeline.valid_pair(trigger(1, 0), trigger(2, 31), settings, BASE + timedelta(hours=1)))
        self.assertFalse(pipeline.valid_pair(trigger(1, 0), trigger(2, 30), settings, BASE + timedelta(minutes=30)))

    def test_expand_uses_original_neighbours_in_both_directions(self):
        rows = [trigger(i) for i in range(1, 10)]
        coverage = {i: "fully_grouped" for i in range(1, 10)}
        coverage[5] = "unresolved"
        jobs = pipeline.expand_jobs(rows, coverage, [], MatchingSettings(), BASE + timedelta(hours=1))
        self.assertEqual([j["ids"] for j in jobs], [[3, 5], [4, 5], [5, 6], [5, 7]])
        self.assertTrue(all(r.get("phone_entry_id") is None for r in rows))

    def test_expand_deduplicates_pairs_and_excludes_existing_and_too_distant(self):
        rows = [trigger(1, 0), trigger(2, 1), trigger(3, 40)]
        jobs = pipeline.expand_jobs(rows, {}, [{"entry": [1], "exit": [2]}], MatchingSettings(), BASE + timedelta(hours=1))
        self.assertEqual(jobs, [])

    def test_expand_only_unresolved_references_can_use_grouped_neighbours(self):
        rows = [trigger(i) for i in range(1, 6)]
        groups = [{"entry": [2], "exit": [3]}, {"entry": [4], "exit": [5]}]
        coverage = {i: "coverage_unknown" for i in range(1, 6)}
        coverage[1] = "unresolved"
        jobs = pipeline.expand_jobs(rows, coverage, groups, MatchingSettings(), BASE + timedelta(hours=1))
        self.assertEqual([j["ids"] for j in jobs], [[1, 2], [1, 3]])

    def test_expand_no_requests_when_all_triggers_already_grouped(self):
        rows = [trigger(i) for i in range(1, 5)]
        groups = [{"entry": [1], "exit": [2]}, {"entry": [3], "exit": [4]}]
        self.assertEqual(pipeline.expand_jobs(rows, {i: "coverage_unknown" for i in range(1, 5)},
                                             groups, MatchingSettings(), BASE + timedelta(hours=1)), [])

    def test_adjacent_36_image_shared_batch_replaces_three_requests(self):
        rows = [trigger(1, identity=True), trigger(2, identity=True), trigger(3, identity=True), trigger(4), trigger(5)]
        jobs = [{"ids": [check["entry_id"], *[r["trigger_id"] for r in check["candidates"]]]} for check in workflow._plan_grouping_adjacent_checks(rows)]
        batches = list(compare.pack(jobs, {r["trigger_id"]: r for r in rows}, MatchingSettings()))
        self.assertEqual(len(batches), 1)
        self.assertEqual(len({i for job in batches[0] for i in job["ids"]}) * 6, 30)

    def test_all_identity_combinations_are_valid_sliding_candidates(self):
        for first, second in ((True, True), (True, False), (False, True), (False, False)):
            rows = [trigger(1, identity=first), trigger(2, identity=second)]
            window = list(pipeline.sliding_windows(rows, MatchingSettings()))[0]
            self.assertEqual(compare.pair_job(*window)["ids"], [1, 2])

    def test_settings_validation(self):
        self.assertEqual(MatchingSettings().model, "typesafe/jev-1.16")
        with patch.object(grouping_matching_settings.repositories, "get_app_setting", return_value=None):
            self.assertEqual(grouping_matching_settings.load(Mock()).model, "typesafe/jev-1.16")
        with patch.object(grouping_matching_settings.repositories, "get_app_setting",
                          return_value='{"model":"typesafe/jev-1.14","max_images":24}'):
            saved = grouping_matching_settings.load(Mock())
        self.assertEqual(saved.model, "typesafe/jev-1.14")
        self.assertEqual(saved.max_images, 24)
        for kwargs in ({"overlap": 6}, {"max_images": 0}, {"visit_minutes": 0}, {"model": "xiaomi/mimo"}):
            with self.assertRaises(ValidationError):
                MatchingSettings(**kwargs)

    def test_estimate_excludes_slide_and_accounts_for_expand(self):
        with patch.object(grouping_matching_settings, "load", return_value=MatchingSettings()), patch.object(grouping_matching_settings, "EXPAND_ENABLED", True):
            result = grouping_estimate.estimate_inputs(Mock(), [[trigger(1), trigger(2)]])
        self.assertFalse(result["direct_enabled"])
        self.assertEqual(result["sliding_batches_estimate"], 0)
        self.assertEqual(result["expand_requests_estimate"], 1)
        self.assertGreater(result["estimated_seconds_max"], 0)

    def test_disabled_slide_preview_returns_clear_validation_error(self):
        with patch.object(grouping_matching_settings, "load", return_value=MatchingSettings()):
            with self.assertRaisesRegex(ValueError, "disabled"):
                grouping_estimate.preview_grouping(Mock(), mode="retry", batch_id=1, start_stage="sliding")


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.saved = {}
        self.stack.enter_context(patch.object(compare.jev_matching, "download_image", side_effect=lambda url: "data:image/jpeg;base64," + hashlib.sha256(url.encode()).hexdigest()))
        self.stack.enter_context(patch.object(compare.repositories, "get_app_setting", side_effect=lambda db, key: self.saved.get(key)))
        self.stack.enter_context(patch.object(compare.repositories, "set_app_setting", side_effect=lambda db, key, value: self.saved.update({key: value})))
        self.stack.enter_context(patch.object(compare.repositories, "merge_script_run_stdout_fields"))
        self.bodies = []
        self.choice = "no_match"
        def dispatch(db, run_id, body, urls, **kwargs):
            self.bodies.append(body)
            results = {key: answer(self.choice if self.choice in q["criteria"] else next(iter(q["criteria"])), q["criteria"]) for key, q in body["questions"].items()}
            return {"model": "typesafe/jev-1.14-20261014", "answers": results, "usage": {"input_tokens": 100, "output_tokens": 10, "cost": .001}}, {}
        self.call = self.stack.enter_context(patch.object(compare.jev_pipeline, "logged_call", side_effect=dispatch))
        self.rows = [trigger(i) for i in range(1, 7)]
        self.engine = compare.Comparisons(Mock(), batch_id=1, location_id=2, rows=self.rows, settings=MatchingSettings())

    def test_deduplicated_state_images_and_independent_fifteen_questions(self):
        jobs = [compare.pair_job(a, b) for a, b in __import__('itertools').combinations(self.rows, 2)]
        result = self.engine.evaluate(jobs, 9, "sliding")
        self.assertEqual(len(result), 15)
        self.assertEqual(self.call.call_count, 1)
        self.assertEqual(len(self.bodies[0]["state"]["images"]), 36)
        self.assertEqual(len(self.bodies[0]["questions"]), 15)
        self.assertNotIn("image_url", json.dumps(self.bodies[0]["questions"]))
        self.assertEqual(self.engine.metrics["cost_usd"], .001)

    def test_cache_reuses_pair_across_stages_and_restart(self):
        job = compare.pair_job(*self.rows[:2])
        self.engine.evaluate([job], 9, "sliding")
        self.engine.evaluate([job], 10, "expand")
        engine = compare.Comparisons(Mock(), batch_id=1, location_id=2, rows=self.rows, settings=MatchingSettings())
        engine.evaluate([job], 11, "expand")
        self.assertEqual(self.call.call_count, 1)
        self.assertEqual(engine.metrics["cache_hits"], 1)

    def test_model_prompt_images_context_and_comparison_type_invalidate_cache(self):
        job = compare.pair_job(*self.rows[:2])
        key = self.engine.key(job)
        self.assertNotEqual(key, self.engine.key({**job, "kind": "relation", "pair": [1, 2], "context": [{"entry": [1], "exit": [3]}]}))
        with patch.object(compare, "PROMPT_VERSION", "next"):
            self.assertNotEqual(key, self.engine.key(job))
        self.engine.settings = MatchingSettings(model="typesafe/jev-1.15")
        self.assertNotEqual(key, self.engine.key(job))
        self.engine.settings = MatchingSettings()
        self.engine.rows[1]["frames"][0]["image_url"] = "https://example.test/new-image.jpg"
        self.assertNotEqual(key, self.engine.key(job))

    def test_identical_image_bytes_are_submitted_once_even_at_different_urls(self):
        self.engine.images.clear()
        self.engine.hashes.clear()
        with patch.object(compare.jev_matching, "download_image", return_value="data:image/jpeg;base64,samebytes"):
            self.engine.evaluate([compare.pair_job(*self.rows[:2])], 9, "sliding")
        self.assertEqual(len(self.bodies[0]["state"]["images"]), 1)
        self.assertEqual(self.engine.metrics["image_submissions"], 1)

    def test_failed_pair_is_not_resent_in_expand_without_new_evidence(self):
        self.call.side_effect = TimeoutError("offline")
        job = compare.pair_job(*self.rows[:2])
        self.engine.evaluate([job], 9, "sliding")
        self.engine.evaluate([job], 10, "expand")
        self.assertEqual(self.call.call_count, 1)
        self.assertEqual(self.engine.metrics["unreported_cost_requests"], 1)

    def test_adjacent_none_not_reused_as_pairwise_no_match(self):
        adjacent = {"kind": "adjacent", "ids": [1, 2, 3], "candidates": [2, 3], "context": {}}
        self.engine.evaluate([adjacent], 9, "adjacent")
        self.engine.evaluate([compare.pair_job(*self.rows[:2])], 10, "sliding")
        self.assertEqual(self.call.call_count, 2)

    def test_context_errors_split_smaller_batches_but_transport_failure_does_not_loop(self):
        dispatch = self.call.side_effect
        def split(db, run_id, body, urls, **kwargs):
            if len(body["questions"]) > 1:
                raise RuntimeError("HTTP 413 context too large")
            return dispatch(db, run_id, body, urls, **kwargs)
        self.call.side_effect = split
        self.engine.evaluate([compare.pair_job(self.rows[0], self.rows[1]), compare.pair_job(self.rows[1], self.rows[2])], 9, "sliding")
        self.assertEqual(self.call.call_count, 3)
        self.assertEqual(self.engine.metrics["api_requests"], 3)
        self.call.reset_mock(side_effect=True)
        self.call.side_effect = TimeoutError("offline")
        results = self.engine.evaluate([compare.pair_job(self.rows[4], self.rows[5])], 10, "expand")
        self.assertEqual(self.call.call_count, 1)
        self.assertEqual(results[0][1]["choice"], "uncertain")

    def test_uncertain_not_repeated_without_new_context_or_persisted_as_negative(self):
        self.choice = "uncertain"
        job = compare.pair_job(*self.rows[:2])
        self.engine.evaluate([job], 9, "sliding")
        self.engine.evaluate([job], 10, "expand")
        self.assertEqual(self.call.call_count, 1)
        self.assertEqual(self.saved, {})

    def test_safety_refusal_never_triggers_context_splitting(self):
        self.call.side_effect = RuntimeError("Request context rejected by safety policy as high risk")
        jobs = [compare.pair_job(self.rows[0], self.rows[1]), compare.pair_job(self.rows[1], self.rows[2])]
        result = self.engine.evaluate(jobs, 9, "sliding")
        self.assertEqual(self.call.call_count, 1)
        self.assertTrue(all(answer["choice"] == "uncertain" for _, answer in result))

    def test_malformed_answer_does_not_become_a_match(self):
        self.call.side_effect = lambda *a, **k: ({"answers": {"q0": {"type": "refusal"}}, "usage": {"cost": .002}}, {})
        result = self.engine.evaluate([compare.pair_job(*self.rows[:2])], 9, "sliding")
        self.assertEqual(result[0][1]["choice"], "uncertain")
        self.assertEqual(self.engine.metrics["cost_usd"], .002)
        self.assertEqual(self.saved, {})

    def test_disabled_auxiliary_questions_are_blocked_before_download_or_api(self):
        for kind in ("coverage", "customer_count"):
            with self.assertRaisesRegex(ValueError, "disabled"):
                self.engine.evaluate([{"kind": kind, "ids": [1], "context": {}}], 9, "adjacent")
        self.call.assert_not_called()


class ResolutionTests(unittest.TestCase):
    def test_shared_trigger_chain_does_not_merge_distinct_visits(self):
        rows = {i: trigger(i) for i in (1, 3, 5)}
        engine = Mock(rows=rows, settings=MatchingSettings())
        engine.evaluate.return_value = [({}, answer("distinct_visit", {"distinct_visit", "same_visit", "conflict", "uncertain"}))]
        groups = [{"group_id": 1, "entry": [1], "exit": [3]}]
        proposal = ({"kind": "pair", "ids": [3, 5]}, answer("partial_match", compare.PAIR_CRITERIA))
        pipeline.accept_pairs(engine, [proposal], groups, 9, "sliding", [])
        self.assertEqual([(g["entry"], g["exit"]) for g in groups], [([1], [3]), ([3], [5])])

    def test_conflicting_shared_actor_is_not_grouped(self):
        engine = Mock(rows={i: trigger(i) for i in (1, 2, 3)}, settings=MatchingSettings())
        engine.evaluate.return_value = [({}, answer("uncertain", {"distinct_visit", "same_visit", "conflict", "uncertain"}))]
        groups = [{"group_id": 1, "entry": [1], "exit": [3]}]
        pipeline.accept_pairs(engine, [({"kind": "pair", "ids": [2, 3]}, answer("match", compare.PAIR_CRITERIA))], groups, 9, "expand", [])
        self.assertEqual(len(groups), 1)

    def test_additional_exit_requires_same_visit_confirmation(self):
        engine = Mock(rows={i: trigger(i) for i in (1, 2, 3)}, settings=MatchingSettings())
        engine.evaluate.return_value = [({}, answer("same_visit", {"distinct_visit", "same_visit", "conflict", "uncertain"}))]
        groups = [{"group_id": 1, "entry": [1], "exit": [2]}]
        pipeline.accept_pairs(engine, [({"kind": "pair", "ids": [1, 3]}, answer("match", compare.PAIR_CRITERIA))], groups, 9, "expand", [])
        self.assertEqual(groups[0]["exit"], [2, 3])

    def test_slide_accepts_selected_match_regardless_of_probability(self):
        for choice in ("match", "partial_match"):
            with self.subTest(choice=choice):
                engine = Mock(rows={i: trigger(i) for i in (1, 2)}, settings=MatchingSettings())
                groups, notes = [], []
                pipeline.accept_pairs(engine, [({"kind": "pair", "ids": [1, 2]}, answer(choice, compare.PAIR_CRITERIA, .4))], groups, 9, "sliding", notes)
                self.assertEqual([(g["entry"], g["exit"]) for g in groups], [([1], [2])])
                self.assertEqual(groups[0]["score"], .4)
                self.assertEqual(notes, [])

    def test_slide_honors_low_probability_shared_event_choice(self):
        engine = Mock(rows={i: trigger(i) for i in (1, 2, 3)}, settings=MatchingSettings())
        engine.evaluate.return_value = [({}, answer("distinct_visit", {"distinct_visit", "same_visit", "conflict", "uncertain"}, .4))]
        groups = [{"group_id": 1, "entry": [1], "exit": [3]}]
        pipeline.accept_pairs(engine, [({"kind": "pair", "ids": [2, 3]}, answer("partial_match", compare.PAIR_CRITERIA, .4))], groups, 9, "sliding", [])
        self.assertEqual(len(groups), 2)

    def test_slide_does_not_accept_negative_or_uncertain_choices(self):
        for choice in ("no_match", "uncertain"):
            engine = Mock(settings=MatchingSettings())
            groups = []
            pipeline.accept_pairs(engine, [({"kind": "pair", "ids": [1, 2]}, answer(choice, compare.PAIR_CRITERIA))], groups, 9, "sliding", [])
            self.assertEqual(groups, [])

    def test_expand_accepts_selected_match_regardless_of_probability(self):
        for choice in ("match", "partial_match"):
            with self.subTest(choice=choice):
                engine = Mock(rows={i: trigger(i) for i in (1, 2)}, settings=MatchingSettings(pair_min_probability=1))
                groups, notes = [], []
                pipeline.accept_pairs(engine, [({"kind": "pair", "ids": [1, 2]}, answer(choice, compare.PAIR_CRITERIA, .47))], groups, 9, "expand", notes)
                self.assertEqual([(g["entry"], g["exit"]) for g in groups], [([1], [2])])
                self.assertEqual(groups[0]["score"], .47)
                self.assertEqual(notes, [])

    def test_expand_shared_event_choice_has_no_probability_cutoff(self):
        for choice in ("distinct_visit", "same_visit", "conflict", "uncertain"):
            with self.subTest(choice=choice):
                engine = Mock(rows={i: trigger(i) for i in (1, 2, 3)}, settings=MatchingSettings())
                engine.evaluate.return_value = [({}, answer(choice, {"distinct_visit", "same_visit", "conflict", "uncertain"}, .4))]
                groups = [{"group_id": 1, "entry": [1], "exit": [2]}]
                pipeline.accept_pairs(engine, [({"kind": "pair", "ids": [1, 3]}, answer("match", compare.PAIR_CRITERIA, .47))], groups, 9, "expand", [])
                self.assertEqual(len(groups), 2 if choice == "distinct_visit" else 1)
                self.assertEqual(groups[0]["exit"], [2, 3] if choice == "same_visit" else [2])

    def test_expand_negative_and_uncertain_answers_remain_unresolved(self):
        for choice in ("no_match", "uncertain"):
            engine, groups = Mock(settings=MatchingSettings()), []
            pipeline.accept_pairs(engine, [({"kind": "pair", "ids": [1, 2]}, answer(choice, compare.PAIR_CRITERIA))], groups, 9, "expand", [])
            self.assertEqual(groups, [])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        # Keep recovery tests exercising the retained implementation for re-enabling.
        patcher = patch.object(grouping_matching_settings, "EXPAND_ENABLED", True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_pipeline(self, rows, *, result_for=None, batch_payload=None):
        stack = ExitStack()
        self.addCleanup(stack.close)
        saved = {}
        stack.enter_context(patch.object(grouping_matching_settings, "load", return_value=MatchingSettings()))
        stack.enter_context(patch.object(workflow, "_refresh_grouping_item_frame_payloads"))
        stack.enter_context(patch.object(workflow, "_grouping_frames_per_trigger", return_value=6))
        stack.enter_context(patch.object(workflow.repositories, "get_app_setting", side_effect=lambda db, key: saved.get(key)))
        stack.enter_context(patch.object(workflow.repositories, "set_app_setting", side_effect=lambda db, key, value: saved.update({key: value})))
        stack.enter_context(patch.object(workflow.repositories, "get_grouping_batch", return_value={"id": 1, "location_id": 2, "window_start": BASE, "window_end": BASE + timedelta(hours=1), "result_payload": batch_payload}))
        stack.enter_context(patch.object(workflow.repositories, "list_grouping_items", return_value=[{"trigger_id": r["trigger_id"], "frame_payload": {"frames": r["frames"]}} for r in rows]))
        stack.enter_context(patch.object(workflow.repositories, "get_trigger", side_effect=lambda db, i: next(r for r in rows if r["trigger_id"] == i)))
        stack.enter_context(patch.object(workflow.repositories, "list_confirmed_non_customer_trigger_ids", return_value=set()))
        stack.enter_context(patch.object(workflow.repositories, "_column_exists", return_value=True))
        for name in ("update_grouping_batch", "merge_script_run_stdout_fields", "finish_script_run"):
            stack.enter_context(patch.object(workflow.repositories, name, return_value="{}"))
        stack.enter_context(patch.object(workflow, "_create_gemini_script_run", side_effect=range(1, 100)))
        stack.enter_context(patch.object(compare.jev_matching, "download_image", side_effect=lambda url: "data:image/jpeg;base64," + url))
        bodies = []
        def dispatch(db, run_id, body, urls, **kwargs):
            bodies.append(body)
            answers = {}
            for key, q in body["questions"].items():
                choice = result_for(q) if result_for else "none" if "none" in q["criteria"] else "coverage_unknown" if "coverage_unknown" in q["criteria"] else "no_match"
                if choice not in q["criteria"] and "unknown" in q["criteria"]:
                    choice = "unknown"
                answers[key] = answer(choice, q["criteria"])
            return {"answers": answers, "model": "typesafe/jev-1.14-20261014", "usage": {}}, {}
        stack.enter_context(patch.object(compare.jev_pipeline, "logged_call", side_effect=dispatch))
        legacy = stack.enter_context(patch.object(workflow, "_call_grouping_vision", side_effect=AssertionError("MiMo must not be called")))
        result = workflow._run_gemini_grouping_for_batch(Mock(), batch_id=1)[0]
        legacy.assert_not_called()
        return result, bodies

    def test_end_to_end_no_match_all_stages_and_no_forced_group(self):
        result, bodies = self.run_pipeline([trigger(1, identity=True), trigger(2), trigger(3)])
        self.assertEqual(result["groups"], [])
        self.assertEqual(result["open_entries"], [1])
        self.assertEqual(result["unknown"], [2, 3])
        self.assertEqual(set(result["diagnostics"]["stages"]), {"adjacent", "expand"})
        self.assertFalse(result["diagnostics"]["sliding_enabled"])

    def test_paused_expand_runs_adjacent_only_and_keeps_unresolved(self):
        with patch.object(grouping_matching_settings, "EXPAND_ENABLED", False):
            result, bodies = self.run_pipeline([trigger(1, identity=True), trigger(2), trigger(3)])
        self.assertEqual(set(result["diagnostics"]["stages"]), {"adjacent"})
        self.assertFalse(result["diagnostics"]["expand_enabled"])
        self.assertEqual(result["open_entries"], [1])
        self.assertEqual(result["unknown"], [2, 3])
        self.assertTrue(all("candidate_1" in question["criteria"] for body in bodies for question in body["questions"].values()))
        self.assertTrue(all(body["model"].startswith("typesafe/jev") for body in bodies))

    def test_end_to_end_missing_signal_forms_verified_visit(self):
        result, _ = self.run_pipeline([trigger(1), trigger(2)], result_for=lambda q: "fully_grouped" if "fully_grouped" in q["criteria"] else "match")
        self.assertEqual([(g["entry"], g["exit"]) for g in result["groups"]], [([1], [2])])
        self.assertFalse(result["groups"][0]["entry_has_identity"])
        self.assertEqual(result["coverage"], {1: "coverage_unknown", 2: "coverage_unknown"})
        self.assertEqual(result["groups"][0]["total_customer"], 0)

    def test_coverage_and_customer_count_questions_are_not_sent(self):
        def results(q):
            return "3" if "unknown" in q["criteria"] else "fully_grouped" if "fully_grouped" in q["criteria"] else "match"
        result, bodies = self.run_pipeline([trigger(1), trigger(2)], result_for=results)
        self.assertEqual(result["groups"][0]["total_customer"], 0)
        self.assertEqual(result["groups"][0]["customer_count_status"], "unknown")
        self.assertFalse(result["diagnostics"]["coverage_api_enabled"])
        self.assertFalse(result["diagnostics"]["customer_count_api_enabled"])
        for body in bodies:
            for q in body["questions"].values():
                self.assertNotIn("fully_grouped", q["criteria"])
                self.assertNotIn("nine_plus", q["criteria"])

    def test_local_coverage_derivation_never_calls_jev(self):
        engine = Mock(rows={1: {}, 2: {}, 3: {}})
        self.assertEqual(pipeline.coverage_for(engine, [{"entry": [1], "exit": [2]}], 1, "adjacent"),
                         {1: "coverage_unknown", 2: "coverage_unknown", 3: "unresolved"})
        engine.evaluate.assert_not_called()

    def test_non_customer_is_excluded_from_all_matching(self):
        row = trigger(1)
        row["motion_person_present"] = 0
        result, bodies = self.run_pipeline([row, trigger(2), trigger(3)])
        self.assertEqual(result["excluded_non_customer_trigger_ids"], [1])
        self.assertTrue(all("t1" not in body["state"]["triggers"] for body in bodies))

    def test_document_simultaneous_entry_exit_example_is_three_separate_groups(self):
        import re
        expected = {(1, 3), (2, 4), (3, 5)}
        def result_for(q):
            if "none" in q["criteria"]:
                return "none"
            if "fully_grouped" in q["criteria"]:
                return "coverage_unknown"
            if "distinct_visit" in q["criteria"]:
                return "distinct_visit"
            pair = tuple(map(int, re.search(r"Compare triggers.t(\d+) with triggers.t(\d+)", q["instructions"]).groups()))
            return "partial_match" if pair in expected else "no_match"
        rows = [trigger(1, identity=True), trigger(2), trigger(3, identity=True), trigger(4), trigger(5)]
        result, _ = self.run_pipeline(rows, result_for=result_for)
        self.assertEqual({(g["entry"][0], g["exit"][0]) for g in result["groups"]}, expected)

    def test_offline_benchmark_scores_shared_visits_without_model_calls(self):
        from app.workers.benchmark_grouping import measure
        truth = {"groups": [{"entry": [1], "exit": [3]}, {"entry": [3], "exit": [5]}]}
        wrong = {"groups": [{"entry": [1], "exit": [3, 5]}]}
        self.assertEqual(measure(truth, truth)["shared_trigger_recovery_rate"], 1)
        self.assertEqual(measure(truth, wrong)["incorrect_groups"], 1)

    def test_expand_rerun_uses_adjacent_checkpoint_and_rejects_slide(self):
        checkpoint = {"version": 1, "architecture": pipeline.VERSION, "input_trigger_ids": [1, 2],
                      "groups": [], "remaining_trigger_ids": [1, 2]}
        batch = {"id": 1, "result_payload": {"stage_checkpoints": {"adjacent": checkpoint, "sliding": {**checkpoint, "notes": ["old Slide"]}}}}
        with patch.object(workflow.repositories, "list_grouping_items", return_value=[{"trigger_id": 1}, {"trigger_id": 2}]):
            result = grouping_rerun.prepare(Mock(), batch, "expand", architecture="sliding")
            self.assertEqual(result["rerun_seed"], checkpoint)
            self.assertEqual(set(result["stage_checkpoints"]), {"adjacent"})
            self.assertEqual([o["stage"] for o in grouping_rerun.options(Mock(), batch, architecture="sliding")], ["adjacent", "expand"])
            with self.assertRaisesRegex(ValueError, "disabled"):
                grouping_rerun.prepare(Mock(), batch, "sliding", architecture="sliding")
            batch["result_payload"]["stage_checkpoints"]["adjacent"] = {**checkpoint, "architecture": "legacy"}
            with self.assertRaises(ValueError):
                grouping_rerun.prepare(Mock(), batch, "expand", architecture="sliding")

    def test_expand_rerun_keeps_adjacent_and_does_not_send_adjacent_questions(self):
        rows = [trigger(1, identity=True), trigger(2), trigger(3)]
        def results(q):
            return "candidate_1" if "candidate_1" in q["criteria"] else "coverage_unknown" if "coverage_unknown" in q["criteria"] else "no_match"
        original, _ = self.run_pipeline(rows, result_for=results)
        payload = {"rerun_start_stage": "expand", "rerun_seed": original["stage_checkpoints"]["adjacent"],
                   "stage_checkpoints": {"adjacent": original["stage_checkpoints"]["adjacent"]}}
        rerun, bodies = self.run_pipeline(rows, result_for=results, batch_payload=payload)
        self.assertEqual(rerun["groups"][0]["entry"], [1])
        self.assertEqual(rerun["groups"][0]["exit"], [2])
        self.assertTrue(all("candidate_1" not in q["criteria"] for body in bodies for q in body["questions"].values()))
