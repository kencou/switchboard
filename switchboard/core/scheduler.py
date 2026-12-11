"""Scheduled prompts. NOT IMPLEMENTED.

The `scheduled_jobs` table exists in core/db.py so the schema is stable, but nothing
reads it yet. Open decisions before building this:
  - trigger format: cron expression, fixed interval, or one-shot timestamp
  - how a job reaches a channel: it needs an `Outbound` from the adapter that owns the channel
  - missed runs after downtime: skip, run once, or catch up

The intended shape is a loop that, for each due job, calls
`Runtime.handle_message(job.channel_id, job.prompt, out)` so the job takes the same
per-channel lock as a user message.
"""

from __future__ import annotations


class Scheduler:
    async def run(self) -> None:
        raise NotImplementedError("The scheduler is not implemented yet; see the module docstring")
