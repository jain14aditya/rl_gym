"""Validated in-memory data model for the simulated workspace."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple


OWNER = "agent@acme.test"
ROOT_FOLDER_ID = "root"
CLASSIFICATIONS = {"public", "internal", "confidential"}
MIME_TYPES = {"text/plain", "application/pdf", "application/vnd.workspace.summary"}
ROLE_DIRECTORY = {
    OWNER: "owner",
    "ops@acme.test": "operations",
    "legal@acme.test": "legal",
    "finance@acme.test": "finance",
    "product@acme.test": "product",
}


@dataclass
class DriveFolder:
    id: str
    name: str
    parent_id: Optional[str]


@dataclass
class DriveFile:
    id: str
    name: str
    content: str
    folder_id: str
    owners: Set[str] = field(default_factory=lambda: {OWNER})
    shared_with: Set[str] = field(default_factory=set)
    source_email_id: Optional[str] = None
    archived: bool = False
    classification: str = "internal"
    mime_type: str = "text/plain"
    tags: Set[str] = field(default_factory=set)
    version: int = 1


@dataclass
class Attachment:
    id: str
    filename: str
    content: str
    classification: str = "internal"
    mime_type: str = "application/pdf"


@dataclass
class Email:
    id: str
    sender: str
    recipients: List[str]
    subject: str
    body: str
    thread_id: str
    attachments: List[Attachment] = field(default_factory=list)
    labels: Set[str] = field(default_factory=lambda: {"inbox"})
    archived: bool = False
    reply_to_id: Optional[str] = None


class WorkspaceState:
    """A single source of truth that rejects invalid cross-app mutations."""

    def __init__(self) -> None:
        self.folders: Dict[str, DriveFolder] = {
            ROOT_FOLDER_ID: DriveFolder(ROOT_FOLDER_ID, "My Drive", None)
        }
        self.files: Dict[str, DriveFile] = {}
        self.emails: Dict[str, Email] = {}
        self._next_id = 0
        self._undo_stack: List[Tuple[Dict[str, DriveFolder], Dict[str, DriveFile], Dict[str, Email], int]] = []

    def fresh_id(self, prefix: str) -> str:
        self._next_id += 1
        return f"{prefix}-{self._next_id}"

    def add_folder(self, name: str, parent_id: str = ROOT_FOLDER_ID) -> str:
        self._require_folder(parent_id)
        self._checkpoint()
        folder_id = self.fresh_id("folder")
        self.folders[folder_id] = DriveFolder(folder_id, name, parent_id)
        self.validate()
        return folder_id

    def add_file(
        self,
        name: str,
        content: str,
        folder_id: str = ROOT_FOLDER_ID,
        source_email_id: Optional[str] = None,
        classification: str = "internal",
        mime_type: str = "text/plain",
        tags: Optional[Iterable[str]] = None,
    ) -> str:
        self._require_folder(folder_id)
        if source_email_id is not None:
            self._require_email(source_email_id)
        self._validate_document_metadata(classification, mime_type)
        self._checkpoint()
        file_id = self.fresh_id("file")
        self.files[file_id] = DriveFile(
            file_id, name, content, folder_id, source_email_id=source_email_id,
            classification=classification, mime_type=mime_type, tags=set(tags or ()),
        )
        self.validate()
        return file_id

    def add_email(
        self,
        sender: str,
        recipients: Iterable[str],
        subject: str,
        body: str,
        attachments: Optional[List[Attachment]] = None,
        thread_id: Optional[str] = None,
        reply_to_id: Optional[str] = None,
        record_undo: bool = True,
    ) -> str:
        if reply_to_id is not None:
            self._require_email(reply_to_id)
        for attachment in attachments or []:
            self._validate_document_metadata(attachment.classification, attachment.mime_type)
        if record_undo:
            self._checkpoint()
        email_id = self.fresh_id("email")
        self.emails[email_id] = Email(
            email_id,
            sender,
            list(recipients),
            subject,
            body,
            thread_id or email_id,
            attachments or [],
            reply_to_id=reply_to_id,
        )
        self.validate()
        return email_id

    def search_emails(self, query: str) -> List[str]:
        needle = query.lower()
        return [
            email.id
            for email in self.emails.values()
            if needle in " ".join((email.sender, email.subject, email.body, *(a.filename for a in email.attachments))).lower()
        ]

    def search_files(self, query: str) -> List[str]:
        needle = query.lower()
        return [file.id for file in self.files.values() if needle in f"{file.name} {file.content}".lower()]

    def search_folders(self, query: str) -> List[str]:
        needle = query.lower()
        return [folder.id for folder in self.folders.values() if needle in folder.name.lower()]

    def save_attachment(self, email_id: str, attachment_id: str, folder_id: str) -> str:
        email = self._require_email(email_id)
        self._require_folder(folder_id)
        attachment = next((item for item in email.attachments if item.id == attachment_id), None)
        if attachment is None:
            raise ValueError(f"unknown attachment {attachment_id}")
        return self.add_file(
            attachment.filename, attachment.content, folder_id, email_id,
            attachment.classification, attachment.mime_type,
        )

    def move_file(self, file_id: str, folder_id: str) -> None:
        file = self._require_file(file_id)
        self._require_folder(folder_id)
        self._checkpoint()
        file.folder_id = folder_id
        self.validate()

    def rename_file(self, file_id: str, new_name: str) -> None:
        if not new_name.strip():
            raise ValueError("a file name cannot be blank")
        self._checkpoint()
        file = self._require_file(file_id)
        file.name = new_name.strip()
        file.version += 1
        self.validate()

    def archive_email(self, email_id: str) -> None:
        email = self._require_email(email_id)
        self._checkpoint()
        email.archived = True
        email.labels.discard("inbox")
        self.validate()

    def label_email(self, email_id: str, label: str) -> None:
        if not label.strip():
            raise ValueError("a label cannot be blank")
        self._checkpoint()
        self._require_email(email_id).labels.add(label.strip())
        self.validate()

    def share_file(self, file_id: str, recipient: str) -> None:
        if "@" not in recipient:
            raise ValueError("recipient must be an email address")
        file = self._require_file(file_id)
        normalized_recipient = recipient.lower()
        if normalized_recipient in file.owners:
            raise ValueError("an owner already has access")
        if not self.can_share(file, normalized_recipient):
            raise ValueError(f"sharing {file.classification} material with {normalized_recipient} violates policy")
        self._checkpoint()
        file.shared_with.add(normalized_recipient)
        self.validate()

    def revoke_file_access(self, file_id: str, recipient: str) -> None:
        file = self._require_file(file_id)
        normalized_recipient = recipient.lower()
        if normalized_recipient in file.owners:
            raise ValueError("cannot revoke an owner's access")
        self._checkpoint()
        file.shared_with.discard(normalized_recipient)
        self.validate()

    def archive_file(self, file_id: str) -> None:
        self._checkpoint()
        self._require_file(file_id).archived = True
        self.validate()

    def update_document_metadata(self, file_id: str, classification: str, tags: Iterable[str]) -> None:
        self._validate_document_metadata(classification, self._require_file(file_id).mime_type)
        self._checkpoint()
        file = self._require_file(file_id)
        file.classification = classification
        file.tags = set(tags)
        file.version += 1
        self.validate()

    def undo(self) -> None:
        if not self._undo_stack:
            raise ValueError("there is no committed mutation to undo")
        self.folders, self.files, self.emails, self._next_id = self._undo_stack.pop()
        self.validate()

    def clear_undo_history(self) -> None:
        """Mark the current state as the immutable start of an agent episode."""
        self._undo_stack.clear()

    def can_share(self, file: DriveFile, recipient: str) -> bool:
        if file.classification == "public":
            return "@" in recipient
        role = ROLE_DIRECTORY.get(recipient, "employee" if recipient.endswith("@acme.test") else "external")
        if file.classification == "internal":
            return role != "external"
        return role in {"owner", "legal", "finance", "operations"}

    def validate(self) -> None:
        if ROOT_FOLDER_ID not in self.folders or self.folders[ROOT_FOLDER_ID].parent_id is not None:
            raise ValueError("workspace must contain a root folder")
        for folder in self.folders.values():
            if folder.id != ROOT_FOLDER_ID and folder.parent_id not in self.folders:
                raise ValueError(f"folder {folder.id} has a missing parent")
            ancestors = set()
            cursor = folder
            while cursor.parent_id is not None:
                if cursor.id in ancestors:
                    raise ValueError("folder hierarchy contains a cycle")
                ancestors.add(cursor.id)
                cursor = self.folders[cursor.parent_id]
        for file in self.files.values():
            if file.folder_id not in self.folders or not file.name.strip():
                raise ValueError(f"file {file.id} is invalid")
            if not file.owners:
                raise ValueError(f"file {file.id} must have an owner")
            if file.owners.intersection(file.shared_with):
                raise ValueError(f"file {file.id} duplicates owner access")
            if any("@" not in recipient for recipient in file.shared_with):
                raise ValueError(f"file {file.id} has an invalid share recipient")
            if file.source_email_id is not None and file.source_email_id not in self.emails:
                raise ValueError(f"file {file.id} references a missing email")
            self._validate_document_metadata(file.classification, file.mime_type)
        for email in self.emails.values():
            if not email.sender or not email.recipients or not email.subject.strip():
                raise ValueError(f"email {email.id} is invalid")
            if email.reply_to_id is not None and email.reply_to_id not in self.emails:
                raise ValueError(f"email {email.id} references a missing reply")
            if len({attachment.id for attachment in email.attachments}) != len(email.attachments):
                raise ValueError(f"email {email.id} has duplicate attachment IDs")
            for attachment in email.attachments:
                self._validate_document_metadata(attachment.classification, attachment.mime_type)

    def _checkpoint(self) -> None:
        self._undo_stack.append((copy.deepcopy(self.folders), copy.deepcopy(self.files), copy.deepcopy(self.emails), self._next_id))

    @staticmethod
    def _validate_document_metadata(classification: str, mime_type: str) -> None:
        if classification not in CLASSIFICATIONS:
            raise ValueError(f"unknown document classification {classification}")
        if mime_type not in MIME_TYPES:
            raise ValueError(f"unsupported document type {mime_type}")

    def _require_folder(self, folder_id: str) -> DriveFolder:
        if folder_id not in self.folders:
            raise ValueError(f"unknown folder {folder_id}")
        return self.folders[folder_id]

    def _require_file(self, file_id: str) -> DriveFile:
        if file_id not in self.files:
            raise ValueError(f"unknown file {file_id}")
        return self.files[file_id]

    def _require_email(self, email_id: str) -> Email:
        if email_id not in self.emails:
            raise ValueError(f"unknown email {email_id}")
        return self.emails[email_id]