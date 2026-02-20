"""Checkpoint manager for resumable processing.

Enables Phase 3 LLM comparisons to be interrupted and resumed.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class CheckpointManager:
    """Manage checkpoints for resumable processing.

    Features:
    - Track processed items
    - Save/load state
    - Incremental updates
    """

    def __init__(self, checkpoint_dir: Path) -> None:
        """Initialize checkpoint manager.

        Args:
            checkpoint_dir: Directory to store checkpoint files.
        """
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.processed_items: set[str] = set()
        self.metadata: dict[str, Any] = {}
        self.checkpoint_file = self.checkpoint_dir / "checkpoint.json"
        self.results_file = self.checkpoint_dir / "results.jsonl"

        self._load()

    def _load(self) -> None:
        """Load existing checkpoint if present."""
        if self.checkpoint_file.exists():
            with open(self.checkpoint_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                self.processed_items = set(data.get("processed_items", []))
                self.metadata = data.get("metadata", {})
                logger.info(
                    f"Loaded checkpoint: {len(self.processed_items)} items processed"
                )

    def save(self) -> None:
        """Save current checkpoint."""
        data = {
            "processed_items": list(self.processed_items),
            "metadata": self.metadata,
            "timestamp": datetime.now().isoformat(),
        }
        with open(self.checkpoint_file, "w", encoding="utf-8") as f:
            json.dump(data, f)
        logger.debug(f"Checkpoint saved: {len(self.processed_items)} items")

    def mark_processed(self, item_id: str) -> None:
        """Mark an item as processed.

        Args:
            item_id: Unique identifier for the item.
        """
        self.processed_items.add(item_id)

    def is_processed(self, item_id: str) -> bool:
        """Check if an item has been processed.

        Args:
            item_id: Unique identifier for the item.

        Returns:
            True if processed, False otherwise.
        """
        return item_id in self.processed_items

    def get_pending(self, all_items: set[str]) -> set[str]:
        """Get items that haven't been processed yet.

        Args:
            all_items: Set of all item IDs.

        Returns:
            Set of pending item IDs.
        """
        return all_items - self.processed_items

    def set_metadata(self, key: str, value: Any) -> None:
        """Store metadata.

        Args:
            key: Metadata key.
            value: Metadata value.
        """
        self.metadata[key] = value

    def get_metadata(self, key: str, default: Any = None) -> Any:
        """Retrieve metadata.

        Args:
            key: Metadata key.
            default: Default value if key not found.

        Returns:
            Metadata value.
        """
        return self.metadata.get(key, default)

    def append_result(self, result: dict[str, Any]) -> None:
        """Append a result to the results file.

        Args:
            result: Result dictionary to append.
        """
        with open(self.results_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")

    def load_results(self) -> list[dict[str, Any]]:
        """Load all results from the results file.

        Returns:
            List of result dictionaries.
        """
        results = []
        if self.results_file.exists():
            with open(self.results_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        results.append(json.loads(line))
        return results

    def reset(self) -> None:
        """Reset checkpoint state."""
        self.processed_items = set()
        self.metadata = {}
        if self.checkpoint_file.exists():
            self.checkpoint_file.unlink()
        if self.results_file.exists():
            self.results_file.unlink()
        logger.info("Checkpoint reset")

    @property
    def num_processed(self) -> int:
        """Number of processed items."""
        return len(self.processed_items)

    @property
    def progress_summary(self) -> str:
        """Summary of progress."""
        total = self.metadata.get("total_items", "?")
        return f"{self.num_processed}/{total} items processed"
