"""Candidate outreach template registry and safe message composer."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from typing import Mapping, Sequence

_PLACEHOLDER_RE = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")
_WHITESPACE_RE = re.compile(r"\n{3,}")


class MissingTemplateVariableError(ValueError):
    """Raised when required outreach template variables are omitted."""


@dataclass(frozen=True)
class OutreachTemplate:
    """Reusable subject and body template keyed by workflow stage."""

    template_id: str
    stage: str
    subject: str
    body: str
    required_vars: frozenset[str] = field(default_factory=frozenset)
    channel: str = "email"

    def all_placeholders(self) -> frozenset[str]:
        """Extract all placeholder variable names referenced by subject and body."""
        found = set(_PLACEHOLDER_RE.findall(self.subject))
        found.update(_PLACEHOLDER_RE.findall(self.body))
        return frozenset(found)


@dataclass(frozen=True)
class ComposedMessage:
    """Rendered outreach message with plain text and HTML variants."""

    template_id: str
    recipient_email: str
    subject: str
    plain_body: str
    html_body: str
    channel: str
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Serialize composed message for queueing or preview."""
        return {
            "template_id": self.template_id,
            "recipient_email": self.recipient_email,
            "subject": self.subject,
            "plain_body": self.plain_body,
            "html_body": self.html_body,
            "channel": self.channel,
            "warnings": list(self.warnings),
        }


DEFAULT_TEMPLATES: tuple[OutreachTemplate, ...] = (
    OutreachTemplate(
        template_id="initial_screen",
        stage="screening",
        subject="Next steps for {{role_title}} at {{company_name}}",
        body=(
            "Hi {{candidate_first_name}},\n\n"
            "Thank you for applying for the {{role_title}} position at {{company_name}}. "
            "We would love to schedule a {{duration_minutes}}-minute introductory conversation.\n\n"
            "Please pick a convenient time here: {{scheduling_link}}\n\n"
            "If you need any accommodations, just reply to this email.\n\n"
            "Best regards,\n{{recruiter_name}}"
        ),
        required_vars=frozenset(
            {"candidate_first_name", "role_title", "company_name", "duration_minutes", "scheduling_link", "recruiter_name"}
        ),
    ),
    OutreachTemplate(
        template_id="interview_confirmation",
        stage="technical",
        subject="Interview confirmed: {{role_title}} on {{interview_date}}",
        body=(
            "Hi {{candidate_first_name}},\n\n"
            "Your {{interview_round}} interview for {{role_title}} is confirmed for "
            "{{interview_date}} at {{interview_time}}.\n\n"
            "Meeting link: {{meeting_link}}\n"
            "Interviewer(s): {{interviewer_names}}\n\n"
            "Best,\n{{recruiter_name}}"
        ),
        required_vars=frozenset(
            {"candidate_first_name", "role_title", "interview_round", "interview_date", "interview_time", "meeting_link", "interviewer_names", "recruiter_name"}
        ),
    ),
    OutreachTemplate(
        template_id="polite_rejection",
        stage="rejected",
        subject="Update regarding your {{role_title}} application",
        body=(
            "Hi {{candidate_first_name}},\n\n"
            "Thank you for taking the time to speak with our team about the {{role_title}} role "
            "at {{company_name}}. After careful consideration, we are moving forward with other "
            "candidates whose background more closely matches our current needs.\n\n"
            "{{optional_feedback}}\n\n"
            "We appreciate your interest and wish you all the best.\n\n"
            "Warmly,\n{{recruiter_name}}"
        ),
        required_vars=frozenset({"candidate_first_name", "role_title", "company_name", "recruiter_name"}),
    ),
    OutreachTemplate(
        template_id="offer_summary",
        stage="offer",
        subject="Offer to join {{company_name}} as {{role_title}}",
        body=(
            "Hi {{candidate_first_name}},\n\n"
            "We are thrilled to extend an offer to join {{company_name}} as {{role_title}}!\n"
            "Key details: base {{base_salary}}, target start date {{start_date}}.\n\n"
            "Review your full offer letter here: {{offer_link}}\n\n"
            "Best,\n{{recruiter_name}}"
        ),
        required_vars=frozenset({"candidate_first_name", "company_name", "role_title", "base_salary", "start_date", "offer_link", "recruiter_name"}),
    ),
)

_DISCOURAGED_PHRASES: tuple[str, ...] = ("unfortunately", "not a culture fit", "overqualified", "guys")


def _plain_to_html(text: str) -> str:
    escaped = html.escape(text.strip())
    paragraphs = [p.replace("\n", "<br>") for p in escaped.split("\n\n")]
    return "".join(f"<p>{p}</p>" for p in paragraphs if p)


class OutreachComposer:
    """Manages templates and renders validated candidate outreach messages."""

    def __init__(self, templates: Sequence[OutreachTemplate] | None = None) -> None:
        items = templates if templates is not None else DEFAULT_TEMPLATES
        self._templates: dict[str, OutreachTemplate] = {t.template_id: t for t in items}

    def register(self, template: OutreachTemplate) -> None:
        """Add or replace a template by template_id."""
        self._templates[template.template_id] = template

    def list_templates(self) -> list[str]:
        """Return sorted registered template IDs."""
        return sorted(self._templates)

    def compose(
        self,
        template_id: str,
        recipient_email: str,
        variables: Mapping[str, object],
        strict: bool = True,
    ) -> ComposedMessage:
        """Render a template with provided variables and emit tone warnings."""
        if template_id not in self._templates:
            raise KeyError(f"Unknown template_id: {template_id}")
        if "@" not in recipient_email or not recipient_email.strip():
            raise ValueError(f"Invalid recipient_email: {recipient_email}")

        template = self._templates[template_id]
        required = template.required_vars or template.all_placeholders()
        missing = sorted(
            name for name in required if name not in variables or str(variables[name]).strip() == ""
        )
        if missing and strict:
            raise MissingTemplateVariableError(
                f"Template '{template_id}' missing required variables: {', '.join(missing)}"
            )

        def _replace(match: re.Match[str]) -> str:
            key = match.group(1)
            val = variables.get(key)
            return "" if val is None else str(val).strip()

        subject = _PLACEHOLDER_RE.sub(_replace, template.subject).strip()
        body = _PLACEHOLDER_RE.sub(_replace, template.body)
        body = _WHITESPACE_RE.sub("\n\n", body).strip()

        warnings: list[str] = []
        if missing:
            warnings.append(f"Rendered with missing optional/required fields: {', '.join(missing)}")
        lower_body = body.lower()
        for phrase in _DISCOURAGED_PHRASES:
            if phrase in lower_body:
                warnings.append(f"Contains discouraged phrasing: '{phrase}'")

        return ComposedMessage(
            template_id=template.template_id,
            recipient_email=recipient_email.strip(),
            subject=subject,
            plain_body=body,
            html_body=_plain_to_html(body),
            channel=template.channel,
            warnings=tuple(warnings),
        )
