"""Tests for the ChatGPT harness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import sessiontrove.harnesses.chatgpt as chatgpt_module
from sessiontrove.harness import Asset, Host
from sessiontrove.harnesses.chatgpt import HARNESS
from sessiontrove.records import (
    AssistantRecord,
    AttachmentPart,
    CustomRecord,
    ImagePart,
    Session,
    TextPart,
    ThinkingPart,
    UnknownPart,
    UserRecord,
)
from sessiontrove.scan import scan_archive

PNG = b"\x89PNG\r\n\x1a\nimage"


def test_has_no_sources(tmp_path: Path) -> None:
    """The archive command copies nothing for ChatGPT."""
    assert HARNESS.sources(Host(home=tmp_path)) == ()


def make_export(root: Path) -> Path:
    export = root / "20260825"
    export.mkdir(parents=True)
    conversation = {
        "id": "chat-1",
        "title": "An exported chat",
        "create_time": 1721391525.0,
        "update_time": 1721391530.0,
        "current_node": "a2",
        "mapping": {
            "root": {"id": "root", "parent": None, "message": None},
            "u1": {
                "id": "u1",
                "parent": "root",
                "message": {
                    "author": {"role": "user", "name": None},
                    "create_time": 1721391525.0,
                    "content": {
                        "content_type": "multimodal_text",
                        "parts": [
                            {
                                "content_type": "image_asset_pointer",
                                "asset_pointer": "file-service://file-image",
                                "size_bytes": len(PNG),
                            },
                            "What is in this image?",
                        ],
                    },
                    "metadata": {
                        "attachments": [
                            {"id": "file-image", "name": "photo.png"},
                            {
                                "id": "file-document",
                                "name": "notes.pdf",
                                "mime_type": "application/pdf",
                                "size": 12,
                            },
                        ]
                    },
                },
            },
            "a1": {
                "id": "a1",
                "parent": "u1",
                "message": {
                    "author": {"role": "assistant", "name": None},
                    "create_time": 1721391527.0,
                    "content": {"content_type": "text", "parts": ["A landscape."]},
                    "metadata": {"model_slug": "gpt-test"},
                },
            },
            "a2": {
                "id": "a2",
                "parent": "a1",
                "message": {
                    "author": {"role": "assistant", "name": None},
                    "create_time": 1721391528.0,
                    "content": {
                        "content_type": "thoughts",
                        "thoughts": [
                            {"summary": "Looking", "content": "Checking details"}
                        ],
                    },
                    "metadata": {"model_slug": "gpt-test"},
                },
            },
        },
    }
    (export / "conversations-000.json").write_text(
        json.dumps([conversation]), encoding="utf-8"
    )
    (export / "conversation_asset_file_names.json").write_text(
        json.dumps(
            {
                "file-image.dat": "photo.png",
                "file-document.dat": "notes.pdf",
            }
        ),
        encoding="utf-8",
    )
    (export / "file-image.dat").write_bytes(PNG)
    (export / "file-document.dat").write_bytes(b"%PDF-1.7\n...")
    return export


def test_finds_conversations_in_an_export_or_its_parent(tmp_path: Path) -> None:
    """An export is found as the root or as a child, without symlinks or dots."""
    export = make_export(tmp_path)
    make_export(tmp_path / ".previous")

    parent_found = scan_archive(tmp_path, (HARNESS,))
    direct_found = scan_archive(export, (HARNESS,))

    assert len(parent_found) == len(direct_found) == 1
    session = direct_found[0]
    assert session == Session(
        path=export / "conversations-000.json",
        key="chat-1",
        id="chatgpt:conversations-000.json#chat-1",
        name="chat-1",
        session_id="chat-1",
        title="An exported chat",
        preview="What is in this image?",
        started="2024-07-19T12:18:45+00:00",
        updated="2024-07-19T12:18:50+00:00",
        author="user",
        agent="chatgpt",
        machine="",
    )

    linked = tmp_path / "linked-export"
    linked.symlink_to(export, target_is_directory=True)
    assert scan_archive(linked, (HARNESS,)) == []


def test_finds_account_export_inside_a_complete_archive(tmp_path: Path) -> None:
    """An export below ``chatGPT/`` of an archive is found."""
    archive = tmp_path / "archive"
    export = make_export(archive / "chatGPT")

    found = scan_archive(archive, (HARNESS,))

    assert len(found) == 1
    session = found[0]
    assert session.id == "chatgpt:chatGPT/20260825/conversations-000.json#chat-1"
    assert session.machine == ""
    assert session.path.parent == export


def test_parses_messages_reasoning_and_attachments(tmp_path: Path) -> None:
    """Messages, thoughts, images, and attachments are converted."""
    export = make_export(tmp_path)
    session = scan_archive(export, (HARNESS,))[0]

    parsed = HARNESS.parse(session)

    assert parsed.agent == "chatgpt"
    assert parsed.current_node == "a2"
    assert [type(record) for record in parsed.records] == [
        UserRecord,
        AssistantRecord,
        AssistantRecord,
    ]
    user, answer, thought = parsed.records
    assert isinstance(user, UserRecord)
    assert isinstance(answer, AssistantRecord)
    assert isinstance(thought, AssistantRecord)
    assert user.header.parent_id is None
    assert answer.header.parent_id == "u1"
    assert answer.model == "gpt-test"
    assert user.parts == (
        ImagePart(
            file="file-image.dat",
            name="photo.png",
            mime_type="image/png",
        ),
        TextPart(text="What is in this image?"),
        AttachmentPart(
            name="notes.pdf",
            mime_type="application/pdf",
            size=12,
            file="file-document.dat",
        ),
    )
    assert thought.parts == (ThinkingPart(text="Checking details"),)


def test_resolves_only_assets_referenced_by_the_conversation(tmp_path: Path) -> None:
    """Only a regular ``.dat`` file referenced by the conversation is served."""
    export = make_export(tmp_path)
    session = scan_archive(export, (HARNESS,))[0]
    outside = tmp_path / "outside.dat"
    outside.write_bytes(PNG)
    (export / "linked.dat").symlink_to(outside)
    (export / "unrelated.dat").write_bytes(b"belongs to no conversation")

    assert HARNESS.asset(session, "file-image.dat") == Asset(
        path=export / "file-image.dat", content_type="image/png", name="photo.png"
    )
    assert HARNESS.asset(session, "file-document.dat") == Asset(
        path=export / "file-document.dat",
        content_type="application/pdf",
        name="notes.pdf",
    )
    assert HARNESS.asset(session, "unrelated.dat") is None
    assert HARNESS.asset(session, "../outside.dat") is None
    assert HARNESS.asset(session, "linked.dat") is None
    assert HARNESS.asset(session, "user.json") is None


def test_parse_ignores_asset_pointers_outside_the_export(tmp_path: Path) -> None:
    """Path traversal in an ``asset_pointer`` is never probed during ``parse``."""
    outside = tmp_path / "secret.dat"
    outside.write_bytes(PNG)
    export = tmp_path / "export"
    export.mkdir()
    shard = export / "conversations-000.json"
    shard.write_text(
        json.dumps(
            [
                {
                    "id": "chat-trav",
                    "mapping": {
                        "u1": {
                            "id": "u1",
                            "message": {
                                "author": {"role": "user"},
                                "content": {
                                    "parts": [
                                        {
                                            "content_type": "image_asset_pointer",
                                            "asset_pointer": "file-service://../secret",
                                        }
                                    ]
                                },
                            },
                        }
                    },
                }
            ]
        ),
        encoding="utf-8",
    )

    session = scan_archive(export, (HARNESS,))[0]
    parsed = HARNESS.parse(session)

    assert parsed.records == ()


def test_parses_code_execution_output_and_unknown_content(tmp_path: Path) -> None:
    """``content.text`` is read for code and tool output, and unknown data stays."""
    export = tmp_path / "export"
    export.mkdir()
    unknown_content = {
        "content_type": "tether_browsing_display",
        "result": "Fetched snippet",
    }
    (export / "conversations-000.json").write_text(
        json.dumps(
            [
                {
                    "id": "chat-code",
                    "current_node": "n4",
                    "mapping": {
                        "n1": {
                            "id": "n1",
                            "parent": None,
                            "message": {
                                "author": {"role": "user"},
                                "content": {"content_type": "text", "parts": ["calc"]},
                            },
                        },
                        "n2": {
                            "id": "n2",
                            "parent": "n1",
                            "message": {
                                "author": {"role": "assistant"},
                                "content": {
                                    "content_type": "code",
                                    "language": "python",
                                    "text": "print(1 + 1)",
                                },
                            },
                        },
                        "n3": {
                            "id": "n3",
                            "parent": "n2",
                            "message": {
                                "author": {"role": "tool", "name": "python"},
                                "content": {
                                    "content_type": "execution_output",
                                    "text": "2\n",
                                },
                            },
                        },
                        "n4": {
                            "id": "n4",
                            "parent": "n3",
                            "message": {
                                "author": {"role": "assistant"},
                                "content": unknown_content,
                            },
                        },
                    },
                }
            ]
        ),
        encoding="utf-8",
    )

    session = scan_archive(export, (HARNESS,))[0]
    parsed = HARNESS.parse(session)

    assert parsed.current_node == "n4"
    assert [record.header.id for record in parsed.records] == ["n1", "n2", "n3", "n4"]
    user, code, output, unknown = parsed.records
    assert isinstance(user, UserRecord)
    assert isinstance(code, AssistantRecord)
    assert code.parts == (TextPart(text="print(1 + 1)"),)
    assert isinstance(output, CustomRecord)
    assert output.custom_type == "tool"
    assert output.raw["parts"] == [{"type": "text", "text": "2\n"}]
    assert isinstance(unknown, AssistantRecord)
    assert unknown.parts == (UnknownPart(raw=unknown_content),)


def test_malformed_parts_do_not_hide_a_conversation(tmp_path: Path) -> None:
    """A user message whose parts are not a list leaves the session listed."""
    message = {"author": {"role": "user"}, "content": {"parts": 7}}
    conversation = {"id": "c1", "mapping": {"n1": {"id": "n1", "message": message}}}
    export = tmp_path / "export"
    export.mkdir()
    shard = export / "conversations-000.json"
    shard.write_text(json.dumps([conversation]), encoding="utf-8")

    assert len(scan_archive(export, (HARNESS,))) == 1


def test_image_only_first_user_turn_keeps_user_starter(tmp_path: Path) -> None:
    """An image-only first user turn keeps starter ``user`` before a peer turn."""
    export = tmp_path / "export"
    export.mkdir()
    (export / "file-img.dat").write_bytes(b"\x89PNG\r\n\x1a\nimg")
    conversation = {
        "id": "c-img",
        "mapping": {
            "n1": {
                "id": "n1",
                "parent": None,
                "message": {
                    "author": {"role": "user"},
                    "content": {
                        "content_type": "multimodal_text",
                        "parts": [
                            {
                                "content_type": "image_asset_pointer",
                                "asset_pointer": "file-service://file-img",
                            }
                        ],
                    },
                },
            },
            "n2": {
                "id": "n2",
                "parent": "n1",
                "message": {
                    "author": {"role": "user"},
                    "content": {"content_type": "text", "parts": ["[from peer] hi"]},
                },
            },
        },
    }
    (export / "conversations-000.json").write_text(
        json.dumps([conversation]), encoding="utf-8"
    )

    [session] = scan_archive(export, (HARNESS,))
    first_user = HARNESS.parse(session).records[0]

    assert isinstance(first_user, UserRecord)
    assert (first_user.author, first_user.sender) == ("user", None)
    assert (session.author, session.sender) == ("user", None)
    assert session.preview == "[from peer] hi"


def test_shard_is_decoded_once_across_listing_and_batch_parses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 15-conversation shard decodes once across reads and reloads on edit."""
    export = tmp_path / "export"
    export.mkdir()
    conversations = [
        {
            "id": f"conv-{index}",
            "title": f"Chat {index}",
            "mapping": {
                "u1": {
                    "id": "u1",
                    "parent": None,
                    "message": {
                        "author": {"role": "user"},
                        "content": {"content_type": "text", "parts": [f"msg {index}"]},
                    },
                }
            },
        }
        for index in range(15)
    ]
    shard = export / "conversations-000.json"
    shard.write_text(json.dumps(conversations), encoding="utf-8")

    real_read = chatgpt_module.read_json_file
    decode_count = 0

    def counting_read(path: Path) -> Any:
        nonlocal decode_count
        if path == shard:
            decode_count += 1
        return real_read(path)

    monkeypatch.setattr(chatgpt_module, "read_json_file", counting_read)

    sessions = scan_archive(export, (HARNESS,))
    assert len(sessions) == 15
    for session in sessions:
        parsed = HARNESS.parse(session)
        assert len(parsed.records) == 1
    assert decode_count == 1

    # Updating the shard invalidates the cached decode.
    conversations[0]["title"] = "Updated Chat 0"
    shard.write_text(json.dumps(conversations), encoding="utf-8")
    updated = HARNESS.parse(sessions[0])
    assert updated.title == "Updated Chat 0"
    assert decode_count == 2
