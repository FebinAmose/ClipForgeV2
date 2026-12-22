import json
import threading
import time
import traceback
from typing import Dict, Any, Optional

from .db import execute, one, now
from .config import DATA


class TaskQueue:
    """Persistent SQLite-backed task queue with crash recovery and progress tracking."""

    def __init__(self):
        self._running = False
        self._worker_thread: Optional[threading.Thread] = None

    def start(self):
        if self._running:
            return
        self._running = True
        self.recover_interrupted_tasks()
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()
        print("[TaskQueue] Background worker started.")

    def stop(self):
        self._running = False

    def recover_interrupted_tasks(self):
        """Reset tasks that were running when the server terminated abruptly."""
        execute(
            '''
            UPDATE tasks
            SET status = 'queued',
                error = 'Recovered after application restart'
            WHERE status = 'running'
            '''
        )
        execute(
            '''
            UPDATE jobs
            SET status = 'queued',
                message = 'Recovered after application restart'
            WHERE status = 'running'
            '''
        )

    def enqueue(self, task_type: str, channel_slug: str, payload: Dict[str, Any]) -> int:
        now_ts = now()
        execute(
            '''
            INSERT INTO tasks(task_type, channel_slug, status, progress, payload, created_at, updated_at)
            VALUES(?, ?, 'queued', 0, ?, ?, ?)
            ''',
            (task_type, channel_slug, json.dumps(payload), now_ts, now_ts)
        )
        task = one('SELECT id FROM tasks ORDER BY id DESC LIMIT 1')
        return task['id'] if task else 0

    def update_task_progress(self, task_id: int, progress: int, message: str = ""):
        execute(
            '''
            UPDATE tasks
            SET progress = ?,
                updated_at = ?
            WHERE id = ?
            ''',
            (progress, now(), task_id)
        )

    def complete_task(self, task_id: int, result: Dict[str, Any]):
        execute(
            '''
            UPDATE tasks
            SET status = 'completed',
                progress = 100,
                result = ?,
                updated_at = ?
            WHERE id = ?
            ''',
            (json.dumps(result), now(), task_id)
        )

    def fail_task(self, task_id: int, error_msg: str):
        execute(
            '''
            UPDATE tasks
            SET status = 'failed',
                error = ?,
                updated_at = ?
            WHERE id = ?
            ''',
            (error_msg, now(), task_id)
        )

    def _worker_loop(self):
        while self._running:
            try:
                task = one(
                    '''
                    SELECT * FROM tasks
                    WHERE status = 'queued'
                    ORDER BY id ASC
                    LIMIT 1
                    '''
                )

                if not task:
                    time.sleep(2)
                    continue

                task_id = task['id']
                task_type = task['task_type']
                channel = task['channel_slug']
                payload = json.loads(task['payload'] or '{}')

                # Mark running
                execute(
                    "UPDATE tasks SET status = 'running', updated_at = ? WHERE id = ?",
                    (now(), task_id)
                )

                if task_type == 'video_clip':
                    # Handled via jobs pipeline
                    self.complete_task(task_id, {'ok': True})
                else:
                    self.fail_task(task_id, f"Unsupported task_type: {task_type}")

            except Exception as e:
                err = traceback.format_exc()
                print(f"[TaskQueue] Task error: {err}")
                if 'task_id' in locals():
                    self.fail_task(task_id, str(e))
            time.sleep(1)


TASK_QUEUE = TaskQueue()
