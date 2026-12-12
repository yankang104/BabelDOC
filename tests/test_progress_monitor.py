import unittest

from babeldoc.progress_monitor import ProgressMonitor


class ProgressMonitorTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.monitor = ProgressMonitor(
            [("Translate Paragraphs", 1), ("Save PDF", 1)],
            progress_change_callback=lambda **event: self.events.append(event),
            report_interval=3600,
        )

    def test_failed_stage_reports_the_last_processed_count(self):
        with self.assertRaisesRegex(RuntimeError, "502"):
            with self.monitor.stage_start("Translate Paragraphs", 113) as stage:
                stage.advance(110)
                stage.advance(2)
                raise RuntimeError("502")

        self.assertEqual(stage.current, 112)
        self.assertEqual(self.events[-1]["type"], "progress_update")
        self.assertEqual(self.events[-1]["stage_current"], 112)
        self.assertEqual(self.events[-1]["stage_total"], 113)
        self.assertAlmostEqual(self.events[-1]["overall_progress"], 49.5575221)

    def test_successful_stage_completes_remaining_skipped_items(self):
        with self.monitor.stage_start("Translate Paragraphs", 113) as stage:
            stage.advance(112)

        self.assertEqual(self.events[-1]["type"], "progress_end")
        self.assertEqual(self.events[-1]["stage_current"], 113)
        self.assertEqual(self.events[-1]["overall_progress"], 50)
