"""Data loader for summit event data in multiple formats."""

import json
import csv
import yaml
import logging
from pathlib import Path
from typing import List, Dict, Union
import pandas as pd
from pypdf import PdfReader

logger = logging.getLogger(__name__)


class SummitDataLoader:
    """Load summit data from various file formats."""

    SUPPORTED_FORMATS = ['.json', '.csv', '.yaml', '.yml', '.xlsx', '.xls', '.pdf']

    def load(self, file_path: Union[str, Path]) -> List[Dict]:
        """Load data from file based on extension.

        Args:
            file_path: Path to the data file

        Returns:
            List of dictionaries containing summit data

        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file format is not supported
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        suffix = file_path.suffix.lower()

        if suffix not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported format: {suffix}. "
                f"Supported formats: {', '.join(self.SUPPORTED_FORMATS)}"
            )

        logger.info(f"Loading data from {file_path}")

        if suffix == '.json':
            return self._load_json(file_path)
        elif suffix == '.csv':
            return self._load_csv(file_path)
        elif suffix in ['.yaml', '.yml']:
            return self._load_yaml(file_path)
        elif suffix in ['.xlsx', '.xls']:
            return self._load_excel(file_path)
        elif suffix == '.pdf':
            return self._load_pdf(file_path)

    def _load_json(self, file_path: Path) -> List[Dict]:
        """Load JSON file.

        Args:
            file_path: Path to JSON file

        Returns:
            List of dictionaries
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Handle both list of objects and nested structure
        if isinstance(data, dict):
            # Check for common keys that might contain the actual data
            result = []
            for key in ['sessions', 'events', 'data', 'speakers']:
                if key in data and isinstance(data[key], list):
                    result.extend(data[key])

            # If no known keys found, treat the dict as a single record
            if not result:
                result = [data]

            return result
        elif isinstance(data, list):
            return data
        else:
            return [data]

    def _load_csv(self, file_path: Path) -> List[Dict]:
        """Load CSV file.

        Args:
            file_path: Path to CSV file

        Returns:
            List of dictionaries
        """
        df = pd.read_csv(file_path)
        # Replace NaN with None
        df = df.where(pd.notna(df), None)
        return df.to_dict('records')

    def _load_yaml(self, file_path: Path) -> List[Dict]:
        """Load YAML file.

        Args:
            file_path: Path to YAML file

        Returns:
            List of dictionaries
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        if isinstance(data, list):
            return data
        elif isinstance(data, dict):
            # Similar logic to JSON
            result = []
            for key in ['sessions', 'events', 'data', 'speakers']:
                if key in data and isinstance(data[key], list):
                    result.extend(data[key])

            if not result:
                result = [data]

            return result
        else:
            return [data]

    def _load_excel(self, file_path: Path) -> List[Dict]:
        """Load Excel file.

        Args:
            file_path: Path to Excel file

        Returns:
            List of dictionaries
        """
        df = pd.read_excel(file_path)
        # Replace NaN with None
        df = df.where(pd.notna(df), None)
        return df.to_dict('records')

    def _load_pdf(self, file_path: Path) -> List[Dict]:
        """Load PDF file and extract text content as a single document.

        Args:
            file_path: Path to PDF file

        Returns:
            List containing a single dictionary with extracted text
        """
        logger.info(f"Extracting text from PDF: {file_path}")

        try:
            reader = PdfReader(str(file_path))

            # Extract text from all pages
            full_text = ""
            for page_num, page in enumerate(reader.pages, 1):
                text = page.extract_text()
                if text:
                    full_text += f"\n\n--- Page {page_num} ---\n\n{text}"

            # Return as a single document record
            return [{
                "title": file_path.stem,  # Use filename without extension as title
                "description": full_text.strip(),
                "type": "document",
                "source": str(file_path.name)
            }]
        except Exception as e:
            logger.error(f"Failed to extract text from PDF {file_path}: {e}")
            return []

    def load_directory(self, dir_path: Union[str, Path]) -> List[Dict]:
        """Load all supported files from a directory.

        Args:
            dir_path: Path to directory

        Returns:
            Combined list of dictionaries from all files
        """
        dir_path = Path(dir_path)

        if not dir_path.is_dir():
            raise ValueError(f"Not a directory: {dir_path}")

        all_data = []

        for file_path in dir_path.iterdir():
            if file_path.suffix.lower() in self.SUPPORTED_FORMATS:
                try:
                    data = self.load(file_path)
                    all_data.extend(data)
                    logger.info(f"Loaded {len(data)} records from {file_path.name}")
                except Exception as e:
                    logger.error(f"Failed to load {file_path.name}: {e}")

        logger.info(f"Total records loaded from directory: {len(all_data)}")
        return all_data
