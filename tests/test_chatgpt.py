import json
from pathlib import Path

from sessiontrove import chatgpt

PNG = b"\x89PNG\r\n\x1a\nimage"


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
    export = make_export(tmp_path)

    parent_found = chatgpt.find(tmp_path)
    direct_found = chatgpt.find(export)

    assert len(parent_found) == len(direct_found) == 1
    summary, session = direct_found[0]
    assert summary == {
        "id": "chatgpt:conversations-000.json#chat-1",
        "name": "chat-1",
        "session_id": "chat-1",
        "title": "An exported chat",
        "preview": "What is in this image?",
        "started": "2024-07-19T12:18:45+00:00",
        "agent": "chatgpt",
        "machine": "",
    }
    assert session.export == export

    linked = tmp_path / "linked-export"
    linked.symlink_to(export, target_is_directory=True)
    assert chatgpt.find(linked) == []


def test_finds_account_export_inside_a_complete_archive(tmp_path: Path) -> None:
    archive = tmp_path / "archive"
    export = make_export(archive / "chatGPT")

    found = chatgpt.find(archive)

    assert len(found) == 1
    summary, session = found[0]
    assert summary["id"] == "chatgpt:chatGPT/20260825/conversations-000.json#chat-1"
    assert summary["machine"] == ""
    assert session.export == export


def test_parses_messages_reasoning_and_attachments(tmp_path: Path) -> None:
    export = make_export(tmp_path)
    _, session = chatgpt.find(export)[0]

    parsed = chatgpt.parse(session)

    assert parsed["agent"] == "chatgpt"
    assert parsed["meta"]["current_node"] == "a2"
    assert [record["kind"] for record in parsed["records"]] == [
        "user",
        "assistant",
        "assistant",
    ]
    user, answer, thought = parsed["records"]
    assert user["parentId"] is None
    assert answer["parentId"] == "u1"
    assert answer["model"] == "gpt-test"
    assert user["parts"] == [
        {
            "type": "image",
            "file": "file-image.dat",
            "name": "photo.png",
            "mimeType": "image/png",
            "size": len(PNG),
        },
        {"type": "text", "text": "What is in this image?"},
        {
            "type": "attachment",
            "name": "notes.pdf",
            "mimeType": "application/pdf",
            "size": 12,
            "file": "file-document.dat",
        },
    ]
    assert thought["parts"] == [{"type": "thinking", "text": "Checking details"}]


def test_resolves_only_assets_inside_the_export(tmp_path: Path) -> None:
    export = make_export(tmp_path)
    _, session = chatgpt.find(export)[0]
    outside = tmp_path / "outside.dat"
    outside.write_bytes(PNG)
    (export / "linked.dat").symlink_to(outside)

    path, mime_type, name = chatgpt.asset(session, "file-image.dat")
    assert path == export / "file-image.dat"
    assert mime_type == "image/png"
    assert name == "photo.png"
    assert chatgpt.asset(session, "../outside.dat") is None
    assert chatgpt.asset(session, "linked.dat") is None
    assert chatgpt.asset(session, "user.json") is None
