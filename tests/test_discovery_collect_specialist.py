import json
from pathlib import Path

from workflows.discovery_collect_specialist import render_collect_input


def test_render_collect_input_requires_approved_packets(tmp_path: Path):
    packet_path = tmp_path / "bundle.json"
    packet_path.write_text(
        json.dumps(
            {
                "packets": [
                    {
                        "packet_id": "pkt-1",
                        "title": "Pending item",
                        "description": "Still under review",
                        "issue_type": "INCOMPLETE",
                        "severity": "HIGH",
                        "component": "demo",
                        "source_path": "workflows/demo.py",
                        "line_number": 10,
                        "confidence": 0.9,
                        "effort_days": 1.0,
                        "evidence_refs": ["workflows/demo.py:10"],
                        "file_scope": ["workflows/demo.py"],
                        "recommended_domain": "infra",
                        "required_skills": ["python"],
                        "estimated_complexity": "medium",
                        "design_status": "current",
                        "design_refs": [],
                        "disposition": "pending_specialist_review",
                        "metadata": {},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    try:
        render_collect_input(packet_path, tmp_path / "collect.md")
    except ValueError as exc:
        assert "No admin-approved packets" in str(exc)
    else:
        raise AssertionError("Expected render_collect_input to reject unapproved packets")


def test_render_collect_input_writes_only_approved_packets(tmp_path: Path):
    packet_path = tmp_path / "bundle.json"
    packet_path.write_text(
        json.dumps(
            {
                "packets": [
                    {
                        "packet_id": "pkt-1",
                        "title": "Approved item",
                        "description": "Ready to collect",
                        "issue_type": "INCOMPLETE",
                        "severity": "HIGH",
                        "component": "demo",
                        "source_path": "workflows/demo.py",
                        "line_number": 10,
                        "confidence": 0.9,
                        "effort_days": 1.0,
                        "evidence_refs": ["workflows/demo.py:10"],
                        "file_scope": ["workflows/demo.py"],
                        "recommended_domain": "infra",
                        "required_skills": ["python"],
                        "estimated_complexity": "medium",
                        "design_status": "current",
                        "design_refs": [],
                        "disposition": "ready_to_collect",
                        "metadata": {},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    output_path = tmp_path / "collect.md"

    rendered_path = render_collect_input(packet_path, output_path)
    rendered = rendered_path.read_text(encoding="utf-8")

    assert rendered_path == output_path
    assert "Approved item" in rendered
    assert "Ready to collect" in rendered
