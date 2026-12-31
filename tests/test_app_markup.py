"""Regression tests for Rich/Textual markup escaping in the TUI inspector."""

import asyncio
import unittest

from gputaskman.app import GpuTaskManager
from gputaskman.collector import ProcRow, Snapshot
from gputaskman.gguf import GgufInfo
from gputaskman.llm import LlmView, Segment
from gputaskman.pdh import ProcGpu
from gputaskman.procinfo import ProcDetail


class AppMarkupEscapingTests(unittest.TestCase):
    def test_inspector_handles_markup_tags_in_process_name_and_model_metadata(self):
        async def run():
            app = GpuTaskManager(interval=60, host=False, system=False)
            gguf = GgufInfo(
                path="model[/red].gguf",
                file_size=1 << 30,
                version=3,
                metadata={
                    "general.name": "model[/red]",
                    "general.architecture": "llama[/bold]",
                },
            )
            llm = LlmView(
                models=[gguf],
                segments=[Segment(label="weights", bytes=1 << 30, kind="weights", exact=True)],
            )
            row = ProcRow(
                pid=123,
                name="proc[/red]",
                kind="LLM",
                gpu=ProcGpu(dedicated=1 << 30, attributed=True, available={"dedicated"}),
                detail=ProcDetail(pid=123, name="proc[/red]"),
                llm=llm,
            )
            snap = Snapshot(
                taken=1.0,
                adapter=None,
                adapters=[],
                nv=None,
                driver="",
                cuda="",
                vram_total=8 << 30,
                vram_used=1 << 30,
                shared_used=0,
                procs=[row],
                backend="wddm",
            )
            async with app.run_test() as pilot:
                app.apply(snap)
                app.selected_key = row.key
                app.render_inspector()
                await pilot.pause()

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
