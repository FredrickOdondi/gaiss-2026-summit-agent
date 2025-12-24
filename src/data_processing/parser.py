"""Parser for normalizing summit event data."""

import logging
import hashlib
import re
from datetime import datetime
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class SummitDataParser:
    """Parse and normalize summit data."""

    def parse_session(self, raw_session: Dict) -> Dict:
        """Parse and normalize a session record.

        Args:
            raw_session: Raw session data dictionary

        Returns:
            Normalized session dictionary
        """
        try:
            session = {
                "id": self._generate_id(raw_session),
                "type": "session",
                "title": str(raw_session.get("title", "")).strip(),
                "description": str(raw_session.get("description", "")).strip(),
                "speaker": str(raw_session.get("speaker", "")).strip(),
                "speaker_id": self._extract_speaker_id(raw_session),
                "track": str(raw_session.get("track", "General")).strip(),
                "date": self._normalize_date(raw_session.get("date")),
                "start_time": self._normalize_time(raw_session.get("start_time")),
                "end_time": self._normalize_time(raw_session.get("end_time")),
                "room": str(raw_session.get("room", "")).strip(),
                "level": str(raw_session.get("level", "intermediate")).strip().lower(),
                "tags": self._extract_tags(raw_session),
                "session_type": str(raw_session.get("type", raw_session.get("session_type", "talk"))).strip().lower()
            }

            # Validate required fields
            if not self._validate_session(session):
                logger.warning(f"Invalid session data: {session.get('id')}")
                return None

            return session

        except Exception as e:
            logger.error(f"Failed to parse session: {e}")
            return None

    def parse_speaker(self, raw_speaker: Dict) -> Dict:
        """Parse and normalize a speaker record.

        Args:
            raw_speaker: Raw speaker data dictionary

        Returns:
            Normalized speaker dictionary
        """
        try:
            speaker = {
                "id": self._generate_speaker_id(raw_speaker),
                "type": "speaker",
                "name": str(raw_speaker.get("name", "")).strip(),
                "bio": str(raw_speaker.get("bio", "")).strip(),
                "company": str(raw_speaker.get("company", "")).strip(),
                "title": str(raw_speaker.get("title", "")).strip(),
                "expertise": raw_speaker.get("expertise", []),
            }

            return speaker

        except Exception as e:
            logger.error(f"Failed to parse speaker: {e}")
            return None

    def _validate_session(self, session: Dict) -> bool:
        """Validate that required session fields are present.

        Args:
            session: Session dictionary

        Returns:
            True if valid, False otherwise
        """
        required_fields = ["title", "speaker"]

        for field in required_fields:
            if not session.get(field):
                logger.warning(f"Missing required field '{field}' in session: {session.get('id')}")
                return False

        return True

    def _normalize_date(self, date_str) -> str:
        """Normalize date to ISO format (YYYY-MM-DD).

        Args:
            date_str: Date string in various formats

        Returns:
            ISO formatted date string
        """
        if not date_str:
            return ""

        date_str = str(date_str).strip()

        # Try various date formats
        formats = [
            "%Y-%m-%d",
            "%m/%d/%Y",
            "%d/%m/%Y",
            "%d-%m-%Y",
            "%B %d, %Y",
            "%b %d, %Y",
            "%Y%m%d"
        ]

        for fmt in formats:
            try:
                dt = datetime.strptime(date_str, fmt)
                return dt.strftime("%Y-%m-%d")
            except ValueError:
                continue

        logger.warning(f"Could not parse date: {date_str}")
        return date_str

    def _normalize_time(self, time_str) -> str:
        """Normalize time to 24-hour format (HH:MM).

        Args:
            time_str: Time string in various formats

        Returns:
            24-hour formatted time string
        """
        if not time_str:
            return ""

        time_str = str(time_str).strip()

        # Try various time formats
        formats = [
            "%H:%M",
            "%I:%M %p",
            "%I:%M%p",
            "%H:%M:%S",
            "%I:%M:%S %p"
        ]

        for fmt in formats:
            try:
                dt = datetime.strptime(time_str, fmt)
                return dt.strftime("%H:%M")
            except ValueError:
                continue

        logger.warning(f"Could not parse time: {time_str}")
        return time_str

    def _extract_tags(self, session: Dict) -> List[str]:
        """Extract tags from session data.

        Args:
            session: Session dictionary

        Returns:
            List of tags
        """
        tags = []

        # From explicit tags field
        if "tags" in session:
            if isinstance(session["tags"], list):
                tags.extend([str(t).strip() for t in session["tags"]])
            elif isinstance(session["tags"], str):
                tags.extend([t.strip() for t in session["tags"].split(",")])

        # Extract from title/description
        text = f"{session.get('title', '')} {session.get('description', '')}"

        # Common tech keywords
        keywords = [
            "AI", "ML", "Machine Learning", "Deep Learning",
            "API", "REST", "GraphQL",
            "Cloud", "AWS", "Azure", "GCP",
            "DevOps", "CI/CD", "Docker", "Kubernetes",
            "Security", "Cybersecurity",
            "Frontend", "Backend", "Full Stack",
            "Database", "SQL", "NoSQL",
            "Mobile", "iOS", "Android",
            "Web", "JavaScript", "Python", "Java", "Go",
            "Data Science", "Analytics", "Big Data"
        ]

        for keyword in keywords:
            if re.search(r'\b' + re.escape(keyword) + r'\b', text, re.IGNORECASE):
                tags.append(keyword)

        # Deduplicate and clean
        tags = list(set([t for t in tags if t]))

        return tags

    def _generate_id(self, session: Dict) -> str:
        """Generate unique ID for session.

        Args:
            session: Session dictionary

        Returns:
            Unique session ID
        """
        # Use title + date + time as unique identifier
        unique_str = (
            f"{session.get('title', '')}"
            f"{session.get('date', '')}"
            f"{session.get('start_time', '')}"
        )

        return hashlib.md5(unique_str.encode()).hexdigest()[:16]

    def _extract_speaker_id(self, session: Dict) -> str:
        """Extract or generate speaker ID.

        Args:
            session: Session dictionary

        Returns:
            Speaker ID
        """
        if "speaker_id" in session:
            return str(session["speaker_id"])

        # Generate from speaker name
        speaker = session.get("speaker", "")
        if speaker:
            return self._generate_speaker_id({"name": speaker})

        return ""

    def _generate_speaker_id(self, speaker: Dict) -> str:
        """Generate unique ID for speaker.

        Args:
            speaker: Speaker dictionary

        Returns:
            Unique speaker ID
        """
        name = speaker.get("name", "")
        return hashlib.md5(name.encode()).hexdigest()[:16]
