"""
data_loader.py
Loads all dataset CSV files into pandas DataFrames and exposes
lookup helpers used by the rest of the pipeline.
"""

import os
import pandas as pd

# Resolve the dataset directory relative to this file
_HERE = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(_HERE, "..", "dataset")


def _csv(name: str) -> pd.DataFrame:
    path = os.path.join(DATASET_DIR, name)
    df = pd.read_csv(path, dtype=str)
    # Strip whitespace from all string columns
    df = df.apply(lambda col: col.str.strip() if col.dtype == "object" else col)
    return df


class DataStore:
    """
    Loads all 13 dataset files once and provides O(1) lookups via dicts.
    """

    def __init__(self):
        # --- raw DataFrames ---
        self.messages = _csv("messages.csv")
        self.sample_messages = _csv("sample_messages.csv")
        self.users = _csv("users.csv")
        self.groups = _csv("groups.csv")
        self.group_members = _csv("group_members.csv")
        self.business_accounts = _csv("business_accounts.csv")
        self.user_business_history = _csv("user_business_history.csv")
        self.message_history = _csv("message_history.csv")
        self.message_events = _csv("message_events.csv")
        self.images = _csv("images.csv")
        self.voice_notes = _csv("voice_notes.csv")
        self.daily_notification_summary = _csv("daily_notification_summary.csv")
        self.output_template = _csv("output.csv")

        # --- lookup dicts (built once for speed) ---
        self._build_indexes()

    # ------------------------------------------------------------------
    # Index builders
    # ------------------------------------------------------------------

    def _build_indexes(self):
        # users keyed by user_id
        self.user_map: dict = {
            row["user_id"]: row.to_dict()
            for _, row in self.users.iterrows()
        }

        # groups keyed by group_id
        self.group_map: dict = {
            row["group_id"]: row.to_dict()
            for _, row in self.groups.iterrows()
        }

        # group_members: (group_id, user_id) -> membership dict
        self.group_member_map: dict = {
            (row["group_id"], row["user_id"]): row.to_dict()
            for _, row in self.group_members.iterrows()
        }

        # group admins: group_id -> list of user_ids with role == 'admin'
        self.group_admins: dict[str, list[str]] = {}
        for _, row in self.group_members.iterrows():
            if row.get("role") == "admin":
                self.group_admins.setdefault(row["group_id"], []).append(row["user_id"])

        # business accounts keyed by business_id
        self.business_map: dict = {
            row["business_id"]: row.to_dict()
            for _, row in self.business_accounts.iterrows()
        }

        # user-business history: (user_id, business_id) -> history dict
        self.user_business_map: dict = {
            (row["user_id"], row["business_id"]): row.to_dict()
            for _, row in self.user_business_history.iterrows()
        }

        # message_history per user_id (list of dicts, newest first)
        self.history_by_user: dict[str, list[dict]] = {}
        for _, row in self.message_history.iterrows():
            uid = row["user_id"]
            self.history_by_user.setdefault(uid, []).append(row.to_dict())

        # message_events keyed by (user_id, message_id)
        self.event_map: dict = {
            (row["user_id"], row["message_id"]): row.to_dict()
            for _, row in self.message_events.iterrows()
        }

        # images keyed by image_id
        self.image_map: dict = {
            row["image_id"]: row["file_path"]
            for _, row in self.images.iterrows()
        }

        # voice notes keyed by voice_note_id
        self.voice_map: dict = {
            row["voice_note_id"]: row["file_path"]
            for _, row in self.voice_notes.iterrows()
        }

        # daily notification summary: (user_id, date) -> dict
        self.notif_summary_map: dict = {
            (row["user_id"], row["date"]): row.to_dict()
            for _, row in self.daily_notification_summary.iterrows()
        }

        # messages keyed by message_id
        self.message_map: dict = {
            row["message_id"]: row.to_dict()
            for _, row in self.messages.iterrows()
        }

    # ------------------------------------------------------------------
    # Public lookup helpers
    # ------------------------------------------------------------------

    def get_user(self, user_id: str) -> dict | None:
        return self.user_map.get(user_id)

    def get_group(self, group_id: str) -> dict | None:
        return self.group_map.get(group_id)

    def get_group_membership(self, group_id: str, user_id: str) -> dict | None:
        return self.group_member_map.get((group_id, user_id))

    def get_group_admin_ids(self, group_id: str) -> list[str]:
        return self.group_admins.get(group_id, [])

    def get_business(self, business_id: str) -> dict | None:
        return self.business_map.get(business_id)

    def get_user_business_history(self, user_id: str, business_id: str) -> dict | None:
        return self.user_business_map.get((user_id, business_id))

    def get_user_history(self, user_id: str, limit: int = 20) -> list[dict]:
        """Return up to `limit` historical messages for a user."""
        return self.history_by_user.get(user_id, [])[:limit]

    def get_event(self, user_id: str, message_id: str) -> dict | None:
        return self.event_map.get((user_id, message_id))

    def get_image_path(self, image_id: str) -> str | None:
        rel = self.image_map.get(image_id)
        if rel is None:
            return None
        return os.path.join(DATASET_DIR, rel)

    def get_voice_path(self, voice_note_id: str) -> str | None:
        rel = self.voice_map.get(voice_note_id)
        if rel is None:
            return None
        return os.path.join(DATASET_DIR, rel)

    def get_recent_notification_load(self, user_id: str) -> list[dict]:
        """Return the last 7 days of notification summary rows for a user."""
        rows = [
            v for (uid, _), v in self.notif_summary_map.items()
            if uid == user_id
        ]
        return sorted(rows, key=lambda r: r.get("date", ""), reverse=True)[:7]

    def get_message(self, message_id: str) -> dict | None:
        return self.message_map.get(message_id)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> None:
        n = len(self.messages)
        assert n == 110, f"Expected 110 messages, got {n}"
        print(f"[data_loader] Loaded {n} messages to classify.")
        print(f"[data_loader] users={len(self.users)}, groups={len(self.groups)}, "
              f"businesses={len(self.business_accounts)}, "
              f"history={len(self.message_history)}, events={len(self.message_events)}")


# Singleton — import and use `store` everywhere
store = DataStore()


if __name__ == "__main__":
    store.validate()
